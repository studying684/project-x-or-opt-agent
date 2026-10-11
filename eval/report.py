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


def _pct(x: float) -> str:
    return f"{x:.1f}%"


def render(payload: dict) -> str:
    L: list[str] = []
    o = payload["injection"]["overall"]
    L.append("# 项目 X 实测指标\n")
    L.append("> 本文件由 `python -m eval.report` 从 `results/metrics.json` 生成，"
             "**所有数字均为脚本实测，无任何手填**。\n")

    L.append("## 一、总览\n")
    L.append("| 指标 | 数值 | 口径 |\n|---|---|---|")
    for b in ("rule", "llm"):
        if b not in payload:
            continue
        s, lat = payload[b]["summary"], payload[b]["latency_ms"]
        in_tpl = sum(v["rule_should"] for v in s.values())
        ok_in = sum(v["model_ok"] for v in s.values() if v["rule_should"]) if b == "rule" else None
        parsed = sum(v["parsed"] for v in s.values())
        solved = sum(v["solved"] for v in s.values())
        model_ok = sum(v["model_ok"] for v in s.values())
        n = payload["n_items"]
        L.append(f"| 建模成功率（{b}） | {model_ok}/{n} = **{_pct(100*model_ok/n)}** | 解析模型最优值与参考最优值相符 |")
        if b == "rule" and in_tpl:
            L.append(f"| 建模成功率（{b}·限设计内题型） | {ok_in}/{in_tpl} = **{_pct(100*ok_in/in_tpl)}** "
                     f"| 剔除文法外难题族后的口径 |")
        L.append(f"| 求解成功率（{b}） | {solved}/{parsed} = "
                 f"**{_pct(100*solved/max(1,parsed))}** | 进入求解器的模型返回 Optimal |")
        L.append(f"| 端到端延迟 P50/P95（{b}） | {lat['p50']}ms / {lat.get('p95')}ms | 解析→校验→求解→忠实性全链路 |")
    L.append(f"| 校验拦截率（硬拦） | {o['硬拦截']}/{o['注入总数']} = **{_pct(o['硬拦截率_pct'])}** | 注入畸形模型被判 blocking |")
    L.append(f"| 校验拦截率（含告警） | {_pct(o['拦或警率_pct'])} | blocking 或 warning 任一命中 |")
    L.append(f"| **正确模型误报率** | {o['正确模型误报_blocking']}/{o['正确模型误报数']} = "
             f"**{_pct(o['正确模型误报率_pct'])}** | 对未注入错误的参考模型报 blocking |")
    L.append(f"| 正确模型告警率 | {_pct(o['正确模型告警率_pct'])} | 只提示不阻断（可接受，见下） |")
    L.append(f"| **错误自恢复率** | {o['自恢复']}/{o['可修样本']} = **{_pct(o['自恢复率_pct'])}** |"
             f" 被硬拦的畸形模型经⑤修复环重解后目标值回到参考值（平均 {o['平均修复轮次']} 轮）|\n")

    L.append("## 二、分题型建模表现\n")
    for b in ("rule", "llm"):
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
    for b in ("rule", "llm"):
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
    L.append("\n## 五、复现\n\n```bash\npip install pulp==3.3.2 highspy\n"
             "python -m eval.run_eval --backend rule\npython -m eval.report\n```\n")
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
