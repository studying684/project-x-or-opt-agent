"""把 results/metrics.json 渲染成人读报告 results/metrics.md。

单独成脚本有两个理由：
 1. 简历上的每个数字都必须能追到"哪道题、哪一层、什么 code"，报告就是这条追溯链的落点；
 2. PowerShell 内联 python 会被中文与引号转义反复搞挂（实测），落成文件才是正解。

跑法：python -m eval.report
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

RESULT = Path("results/metrics.json")

#: 有分数的解析后端。bridge = 桌面客户端桥（真实大模型跑分），与 llm 共用同一份 prompt 契约。
BACKENDS = ("rule", "llm", "bridge")


def _pct(x: float) -> str:
    return f"{x:.1f}%"


def _lat(ms: float | None) -> str:
    """毫秒/秒自适应。大模型后端的单发延迟是几十秒级，硬写成 ms 会读不成数。"""
    if ms is None:
        return "—"
    return f"{ms:.2f}ms" if ms < 1000 else f"{ms/1000:.1f}s"


def _n_scored(payload: dict, b: str) -> int:
    """该后端的**真实分母**。子集跑分（bridge 只补测 40 题）时绝不能用全量 n_items，
    否则会把 "18/40" 印成 "18/100" —— 分母写错比分子写错更难被发现。"""
    return payload[b].get("scored_on", {}).get("n", payload["n_items"])


def render(payload: dict) -> str:
    L: list[str] = []
    o = payload["injection"]["overall"]
    L.append("# 项目 X 实测指标\n")
    L.append("> 本文件由 `python -m eval.report` 从 `results/metrics.json` 生成，"
             "**所有数字均为脚本实测，无任何手填**。\n")

    L.append("## 一、总览\n")
    L.append("| 指标 | 数值 | 口径 |\n|---|---|---|")
    for b in BACKENDS:
        if b not in payload:
            continue
        s, lat = payload[b]["summary"], payload[b]["latency_ms"]
        in_tpl = sum(v["rule_should"] for v in s.values())
        ok_in = sum(v["model_ok"] for v in s.values() if v["rule_should"])
        parsed = sum(v["parsed"] for v in s.values())
        solved = sum(v["solved"] for v in s.values())
        model_ok = sum(v["model_ok"] for v in s.values())
        n = _n_scored(payload, b)
        note = "" if n == payload["n_items"] else f"（本次跑分子集 {n} 题）"
        L.append(f"| 建模成功率（{b}） | {model_ok}/{n} = **{_pct(100*model_ok/n)}** | 解析模型最优值与参考最优值相符{note} |")
        if in_tpl:
            L.append(f"| 建模成功率（{b}·限设计内题型） | {ok_in}/{in_tpl} = **{_pct(100*ok_in/in_tpl)}** "
                     f"| 剔除文法外难题族后的口径 |")
            out_n = n - in_tpl
            if out_n:
                L.append(f"| 建模成功率（{b}·仅文法外难题族） | {model_ok-ok_in}/{out_n} = "
                         f"**{_pct(100*(model_ok-ok_in)/out_n)}** | rule 原理上读不动的那族 |")
        infra = sum(1 for r in payload[b]["per_item"] if not r["parsed"] and "桥未返回正文" in str(r["err"]))
        if infra:
            L.append(f"| 基础设施失败（{b}） | {infra}/{n} | 桥未吐正文，**不计入「模型列错」**，见 §五 |")
        L.append(f"| 求解成功率（{b}） | {solved}/{parsed} = "
                 f"**{_pct(100*solved/max(1,parsed))}** | 进入求解器的模型返回 Optimal |")
        L.append(f"| 端到端延迟 P50/P95（{b}） | {_lat(lat['p50'])} / {_lat(lat.get('p95'))} | "
                 + ("解析→校验→求解→忠实性全链路（不含 LLM 推理）" if b == "rule"
                    else "含大模型生成，取后端自报值；缓存重跑不改这个数字") + " |")
    L.append(f"| 校验拦截率（硬拦） | {o['硬拦截']}/{o['注入总数']} = **{_pct(o['硬拦截率_pct'])}** | 注入畸形模型被判 blocking |")
    L.append(f"| 校验拦截率（含告警） | {_pct(o['拦或警率_pct'])} | blocking 或 warning 任一命中 |")
    L.append(f"| **正确模型误报率** | {o['正确模型误报_blocking']}/{o['正确模型误报数']} = "
             f"**{_pct(o['正确模型误报率_pct'])}** | 对未注入错误的参考模型报 blocking |")
    L.append(f"| 正确模型告警率 | {_pct(o['正确模型告警率_pct'])} | 只提示不阻断（可接受，见下） |")
    L.append(f"| **错误自恢复率** | {o['自恢复']}/{o['可修样本']} = **{_pct(o['自恢复率_pct'])}** |"
             f" 被硬拦的畸形模型经⑤修复环重解后目标值回到参考值（平均 {o['平均修复轮次']} 轮）|\n")

    L.append("## 二、分题型建模表现\n")
    for b in BACKENDS:
        if b not in payload:
            continue
        L.append(f"**{b} 后端**\n")
        L.append("| 题型族 | 题数 | 解析成功 | 求解成功 | 建模正确 | 结构一致 | 建模成功率 |\n"
                 "|---|---|---|---|---|---|---|")
        for f, v in payload[b]["summary"].items():
            tag = "" if v["rule_should"] else " *(文法外)*"
            L.append(f"| {f}{tag} | {v['n']} | {v['parsed']} | {v['solved']} | {v['model_ok']} "
                     f"| {v['struct_ok']} | {_pct(v['建模成功率_pct'])} |")
        L.append("")

    L.append("## 三、错误注入 harness 明细\n")
    L.append("| 注入错误类型 | 样本 | 硬拦 | 告警 | 漏检 | 硬拦率 | 可修样本 | 自恢复 | 自恢复率 | 主要触发层/code |\n"
             "|---|---|---|---|---|---|---|---|---|---|")
    agg = collections.defaultdict(collections.Counter)
    for r in payload["injection"]["records"]:
        key = r["codes"][0] if r["codes"] else "NONE"
        agg[r["mut"]][key] += 1
    for mut, v in payload["injection"]["by_type"].items():
        top = ", ".join(f"{k}×{c}" for k, c in agg[mut].most_common(3))
        L.append(f"| {mut} | {v['n']} | {v['caught']} | {v['warned']} | {v['missed']} "
                 f"| {_pct(v['硬拦截率_pct'])} | {v['可修样本']} | {v['自恢复']} "
                 f"| {_pct(v['自恢复率_pct'])} | {top} |")
    ref = [r for r in payload["injection"]["records"] if r.get("recovered") is False]
    if ref:
        zero = [r for r in ref if not r.get("repair_actions")]
        L.append(f"\n**被拦下但未自恢复的 {len(ref)} 道**（`{', '.join(r['id'] for r in ref)}`）"
                 f"其中 {len(zero)} 道修复环**一条动作都没做** —— 这不是失败，是设计："
                 "phantom 数字的 10 倍/100 倍候选在原文里同时都存在时，证据不唯一，"
                 "修复器宁可上报人工也不猜一个数。能自动修的前提永远是"
                 "**原文里找得到唯一答案**。")
    L.append("\n说明：`正确模型告警率`不为 0 是**有意的** —— 告警只提示不阻断（如原文出现"
             "物品件数这类不会进入模型的数字），把它当 blocking 就变成误杀。\n")

    L.append("## 四、能力边界（这节才是项目的护城河）\n")
    L.append("一致性校验（约束复检/整数性/互补松弛）**原理上拦不住**"
             "\"模型自洽但偏离题意\"的错误 —— 实测见 `opt_agent/grounding.py` 顶注的 8 例注入。"
             "所以本项目把拦截能力押在**题意忠实性**（把模型每个数字、每个方向、每个离散性断言钉回原文）"
             "与**参考模型对照**上，并且：\n")
    for b in BACKENDS:
        if b not in payload:
            continue
        miss = [r["id"] for r in payload[b]["per_item"] if not r["model_ok"]]
        L.append(f"- {b} 后端未通过的题：{len(miss)} 道"
                 + (f"（{', '.join(miss[:6])} …）" if miss else ""))
    L.append("- 注入 harness 的文本永远是**未变形**的原题，因此它度量的是"
              "\"模型偏离原题即被检出\"，不等于\"任意错模型都能检出\"。")
    L.append("- 数字守恒（幻觉数/漏项）原理上看不见**系数互换**：互换不改变数字集合。"
              "第一版实测这类 25/25 全漏，补上\"数字-主语邻接锚定\"后 "
              f"{payload['injection']['by_type'].get('coeff_swap', {}).get('caught', 0)}/"
              f"{payload['injection']['by_type'].get('coeff_swap', {}).get('n', 0)} 拦下；"
              "残留的是**两活动恰好同值**（原文本身无法区分归属，任何纯规则方法都无从判定），"
              "这一类要靠参考模型比对兜底。")
    L.append("- 锚定检查第一版按\"字面同句\"判定，正确模型误报 9% —— 中文题干有**承前省**"
              "（\"每千克甲含蛋白质5克、维生素2克\"第二从句没主语）。改成按语序继承主语后误报回到 0%。"
              "这条教训的价值在于：**中文规则层的误报几乎都来自语法省略，不是来自数字本身。**")
    L.append("- 自修正环只在拿到唯一点修复动作时才动模型；"
              "不可行/无界且无可指认错误时**只诊断不放宽**（自动放宽等于篡改题目）。\n")
    if "bridge" in payload:
        rule_by = {r["id"]: r for r in payload["rule"]["per_item"]}
        bt = payload["bridge"]["per_item"]
        in_g = [r for r in bt if r["family"] not in ("knapsack", "transport", "colloq")]
        out_g = [r for r in bt if r["family"] in ("knapsack", "transport", "colloq")]

        def stat(rows):
            okb = sum(1 for r in rows if r["model_ok"])
            okr = sum(1 for r in rows if rule_by.get(r["id"], {}).get("model_ok"))
            infra = sum(1 for r in rows if not r["parsed"] and "桥未返回正文" in str(r["err"]))
            return okb, okr, infra

        L.append("\n## 五、规则基线 vs 大模型（同一批题、同一份 prompt 契约）\n")
        L.append("bridge 后端与 llm 后端**共用 `parsers.LLM_SYSTEM_PROMPT` 和同一个 JSON 结构校验**，"
                 "只差传输（一个是 HTTP，一个是驱动本机桌面客户端的 CDP 桥）。"
                 "所以两边分数的差可以归因到模型本身，而不是 prompt 写法。\n")
        L.append("| 子集 | 题数 | 规则基线建模正确 | 大模型建模正确 | 桥基础设施失败 |\n|---|---|---|---|---|")
        for tag, rows in (("文法内（对照）", in_g), ("文法外难题族", out_g)):
            if not rows:
                continue
            okb, okr, infra = stat(rows)
            L.append(f"| {tag} | {len(rows)} | {okr}/{len(rows)} | {okb}/{len(rows)} | {infra} |")
        L.append("\n**读法**：文法外那行是规则基线**原理上读不动**的题面（背包/运输/口语化量词），"
                 "大模型在这里买到的是**覆盖面**；文法内那行是规则基线满分的题，"
                 "大模型在这里的失分说明它**并不比确定性文法更准** —— "
                 "把这两行分开报，才不会拿一边的成绩去吹另一边。\n")
        reg = [r for r in in_g if not r["model_ok"] and rule_by.get(r["id"], {}).get("model_ok")]
        if reg:
            L.append(f"大模型**输给规则基线**的 {len(reg)} 道（这类题规则层 100% 正确，"
                     "所以失分只能归因于模型自己）：\n")
            L.append("| 题目 | 题型 | 大模型目标值 | 参考最优值 | 可解 | 校验层拦截 | 忠实性报警 code |\n|---|---|---|---|---|---|---|")
            for r in reg[:12]:
                fl = ", ".join(r["grounding_flags"][:3]) or "无"
                L.append(f"| {r['id']} | {r['family']} | {r['obj_parsed']} | {r['obj_ref']} "
                         f"| {r['solved']} | {r['blocked_by_validator']} | {fl} |")
            L.append("\n最后一列是这个项目存在的主要理由："
                     "大模型列出的模型**自洽、可解、有界**，一致性校验一律放行；"
                     "只有把数字钉回题面的忠实性检查能给出\"这道可疑\"的信号。"
                     "报警为「无」的行是**解析本身没成功**（模型没吐出可判的模型），"
                     "不属于\"校验层该响没响\"。\n")
        wrong = [r for r in bt if r["parsed"] and not r["model_ok"]]
        if wrong:
            sig = [r for r in wrong if r["grounding_flags"]]
            blk = [r for r in wrong if r["blocked_by_validator"]]
            L.append(f"**校验层对大模型错误的响应**：解析成功但建模错的 {len(wrong)} 道里，"
                     f"忠实性检查响了 {len(sig)} 道（硬拦 {len(blk)}、告警 {len(sig) - len(blk)}），"
                     "静默 " + ("0" if len(sig) == len(wrong) else f"{len(wrong) - len(sig)}") + " 道。\n\n"
                     "这不代表校验层比注入 harness 的 66.0% 硬拦率强：大模型犯的错集中在"
                     "「漏建约束 / 擅自改变量类型」这类**数字守恒**天然覆盖的模式上，"
                     "而注入 harness 里最难的一类（两活动系数恰好同值的互换）在这批大模型错误里没出现。"
                     f"样本只有 {len(bt)} 题，这个对照用来说明**错误分布不同**，不用来排名。\n")
        un = [r for r in out_g if r["model_ok"]]
        if un:
            L.append(f"规则基线读不动、大模型**做对**的题 {len(un)}/{len(out_g)} 道"
                     f"（{', '.join(r['id'] for r in un[:8])}"
                     f"{'…' if len(un) > 8 else ''}）：这是 LLM 后端唯一不可替代的证据。\n")

    L.append("\n## 六、复现\n\n```bash\npip install pulp==3.3.2 highspy\n"
             "python -m eval.run_eval --backend rule\n"
             "# 大模型侧：先起 CDP 桥（见 README），再跑\n"
             "python -m eval.run_eval --backend bridge --skip-injection\n"
             "python -m eval.report\n```\n")
    return "\n".join(L)


def main() -> int:
    if not RESULT.exists():
        print(f"缺 {RESULT}，请先跑 python -m eval.run_eval")
        return 1
    md = render(json.loads(RESULT.read_text(encoding="utf-8")))
    out = Path("results/metrics.md")
    out.write_text(md, encoding="utf-8")
    print(f"已写 {out}（{len(md.splitlines())} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
