"""Gradio 交互界面：贴中文题干 → 模型 / 最优解 / 四层检查 / 修复轨迹。

跑法：python app.py    （默认 7860；本机演示用，不公网暴露）

界面上那个「注入一个真实错误，看它被拦下并自愈」的按钮是这个项目存在的理由：
它把 README §二/§三 的论点变成可当场操作的东西 —— 一致性检查一路绿灯的错，
忠实性检查能抓出来，而且修复动作可以逐条解释。
"""

from __future__ import annotations

import random

import gradio as gr

from eval.run_eval import MUTATORS, attempt_repair, mutate
from opt_agent.agent import diagnose_infeasible, run_agent
from opt_agent.builder import solve
from opt_agent.grounding import check_grounding
from opt_agent.rule_parser import parse_rule
from opt_agent.schema import ProblemSpec
from opt_agent.validator import validate

# 四条示例**逐字取自评测集**（eval/dataset.py），不另外手写 ——
# 界面上演示的题干必须与 metrics.json 里跑分的题干是同一批，否则"可复现"就断了。
# 后两条是**故意**留在 rule 文法外的：演示"吃不下时如实说吃不下"，而不是硬凑一个模型。
EXAMPLES = {
    "生产计划 prod2-001（文法内·整数）":
        "某工厂计划生产甲、乙两种产品。每件甲利润10元，每件乙利润8元。"
        "原料共有83单位，每件甲消耗5、每件乙消耗1；设备工时共有63小时，"
        "每件甲消耗1、每件乙消耗6。问各产品各生产多少，可使总利润最大？",
    "营养配比 diet-001（文法内·下界/minimize）":
        "某食堂要配一份营养餐，需要甲、乙两种食材。每千克甲成本1.9元，每千克乙成本1.7元。"
        "每千克甲含脂肪3克、纤维11克，每千克乙含脂肪7克、纤维8克。"
        "一份餐至少需要脂肪45克、纤维39克。要求成本最小。",
    "运输调运 tp-001（文法外·演示拒答）":
        "公司有 A、B 两个仓库，要往 C、D、E 三个销售点调货。A仓可发出52吨。B仓可发出36吨。"
        "C点需要14吨。D点需要40吨。E点需要34吨。单位运费：从A到C每9元，从A到D每1元，"
        "从A到E每2元，从B到C每1元，从B到D每9元，从B到E每4元。求总运费最小。",
    "口语化 cq-001（文法外·演示拒答）":
        "小张开了一家甜品店，主要卖外卖套餐A和外卖套餐B。外卖套餐A卖出一个能赚9块，"
        "外卖套餐B是16块。店里面粉一共就114斤，外卖套餐A一个要用5斤，外卖套餐B一个用3斤。"
        "人工也只有34个钟头，外卖套餐A一个耗1个钟头，外卖套餐B一个耗3个钟头。"
        "帮小张算下今天各做多少个最划算。",
}
DEFAULT = "生产计划 prod2-001（文法内·整数）"


def _issues_md(v, g) -> str:
    rows = ["| 严重度 | 检查 code | 说明 |", "|---|---|---|"]
    for it in list(v.issues) + list(g.issues):
        rows.append(f"| {it.severity} | `{it.code}` | {it.message} |")
    if len(rows) == 2:
        rows.append("| — | — | 无报警 |")
    rows.append("")
    rows.append(f"- 一致性校验跑了：`{', '.join(v.checks_run) or '-'}`")
    rows.append(f"- 忠实性对齐：方向核对 {g.matched.get('sense_checked', 0)} 处、"
                f"系数归属锚定 {g.matched.get('anchor_checked', 0)} 处")
    return "\n".join(rows)


def _solution_md(spec: ProblemSpec, res) -> str:
    if not res.ok:
        return f"**{res.status}** — {(res.error or '')[:200]}"
    lines = ["| 变量 | 类型 | 最优值 | 目标系数 |", "|---|---|---|---|"]
    for v in spec.variables:
        val = res.solution.get(v.name)
        lines.append(f"| {v.name}（{v.description or '-'}） | {v.type} | "
                     f"{val if val is None else round(val, 4)} | {spec.objective.get(v.name, 0)} |")
    lines.append("")
    lines.append(f"**目标函数值 = {res.objective_value:.4f}**（{spec.sense}） · "
                 f"求解器 {res.solver_name} · {res.elapsed_sec * 1000:.1f}ms")
    return "\n".join(lines)


def full_run(text: str, backend: str):
    text = (text or "").strip()
    if not text:
        return "请在左侧输入题干。", "", "", ""
    out = run_agent(text, backend=backend)
    if not out.ok or out.spec is None or out.result is None:
        why = out.error or out.diagnosis
        return (f"**链路未通过**（后端 {out.backend}）：{why}\n\n"
                "这通常是文法外题型 —— 换 `llm` 后端，或按 README §四 的口径承认它超纲。",
                "", "", _attempts_md(out))
    v, g = out.validation, out.grounding
    return (_solution_md(out.spec, out.result),
            _issues_md(v, g),
            out.spec.to_dict(),
            _attempts_md(out))


def _attempts_md(out) -> str:
    if not out.attempts:
        return "_本轮未产生检查轨迹（解析阶段就未通过）。_"
    lines = ["| 轮次 | blocking | 修复动作 |", "|---|---|---|"]
    for a in out.attempts:
        acts = "<br>".join(a.actions) if a.actions else "—（无 blocking，无需修）"
        lines.append(f"| 第 {a.round + 1} 轮 | {', '.join(a.blocking) or '无'} | {acts} |")
    lines.append("")
    lines.append(f"共 {out.rounds} 轮 · 端到端 {out.latency_sec * 1000:.1f}ms"
                 + ("（已升级到 llm 后端）" if out.escalated else ""))
    return "\n".join(lines)


def inject_and_recover(text: str, kind: str):
    """把参考模型注入成畸形模型 → 看它被哪一层拦下、修复环怎么改回去。"""
    pr = parse_rule(text)
    if not pr.ok or pr.spec is None:
        return (f"该题干不在 rule 文法内（{pr.error}），换生产计划/营养配比示例来演示。", "", "")
    ref = pr.spec
    ref_res = solve(ref)
    spec, changed = mutate(ref, kind, random.randrange(10_000))
    if spec is None:
        return (f"注入 `{kind}` 未产出可用模型（结构层直接拒收：changed={changed}）"
                " —— 这本身就是拦截，谈不上修复。", "", "")
    res = solve(spec)
    v, g = validate(spec, res), check_grounding(spec, text)
    blocking = list(v.blocking_codes) + g.blocking_codes
    head = [f"**注入的错误**：`{kind}` — {MUTATORS[kind]}",
            f"注入后最优值 = {f'{res.objective_value:.4f}' if res.ok else res.status}"
            f" · 参考最优值 = {f'{ref_res.objective_value:.4f}' if ref_res.ok else ref_res.status}",
            f"拦下的层级/检查：{', '.join(f'`{c}`' for c in blocking) or '—— 没拦住，见 README §四'}", ""]
    rres, rrounds, traj = attempt_repair(spec, text)
    head.append("**修复环动作**：")
    for i, step in enumerate(traj, 1):
        head.append(f"- 第 {i} 轮：" + "；".join(step))
    if not traj:
        head.append("- （一条动作都没做：证据不唯一时按设计收手，不猜数）")
    same = bool(rres.ok and ref_res.ok and rres.objective_value is not None
                and ref_res.objective_value is not None
                and abs(rres.objective_value - ref_res.objective_value) <= 1e-6 * max(
                    1.0, abs(ref_res.objective_value)))
    head.append(f"\n修复后重解：{rres.status} · 目标值 "
                f"{rres.objective_value if rres.ok else '-'} · 轮次 {rrounds + 1}"
                f" · {'**已回到参考最优值**' if same else '未回到参考值（见 §三「不修」原则）'}")
    diag = ""
    if rres.status == "Infeasible":
        diag = "\n\n不可行冲突候选：" + str(diagnose_infeasible(spec))
    return "\n".join(head) + diag, spec.to_dict(), rres and _solution_md(spec, rres)


def build() -> gr.Blocks:
    with gr.Blocks(title="LLM 驱动的运筹优化 Agent") as demo:
        gr.Markdown("# LLM 驱动的运筹优化 Agent\n"
                    "中文题干 → 数学规划模型 → 求解 → **一致性校验 + 题意忠实性** → 证据驱动的自修正。"
                    "指标口径见 [README](README.md)。")
        with gr.Row():
            with gr.Column(scale=1):
                txt = gr.Textbox(label="中文题干", value=EXAMPLES[DEFAULT], lines=7)
                backend = gr.Radio(["rule", "llm"], value="rule", label="解析后端")
                run_btn = gr.Button("跑全链路", variant="primary")
                gr.Markdown("---\n**演示拦截与自愈**（这是本项目的重点）")
                mut = gr.Radio(list(MUTATORS), value="sense_flip", label="注入错误类型")
                inj_btn = gr.Button("注入错误 → 看拦截与自愈")
                pick = gr.Dropdown(list(EXAMPLES), label="载入示例题干")
                load_btn = gr.Button("载入")
            with gr.Column(scale=2):
                sol_md = gr.Markdown(label="求解结果")
                chk_md = gr.Markdown(label="四层检查报告")
                traj_md = gr.Markdown(label="修复轨迹")
                spec_js = gr.JSON(label="ProblemSpec（建模真源）")

        load_btn.click(lambda k: EXAMPLES[k], pick, txt)
        run_btn.click(full_run, [txt, backend], [sol_md, chk_md, spec_js, traj_md])
        inj_btn.click(inject_and_recover, [txt, mut], [chk_md, spec_js, sol_md])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860, share=False)
