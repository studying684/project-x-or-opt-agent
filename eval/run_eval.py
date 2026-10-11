"""指标跑分：四个简历数字全部由本脚本**实测**产出，不许手填。

跑法（在项目根目录）：
    python -m eval.run_eval                 # 默认 rule 后端
    python -m eval.run_eval --backend llm   # 需先配 OPT_LLM_* 环境变量
    python -m eval.run_eval --backend both  # rule vs llm 对照

产出：
    results/metrics.json      机器可读全量
    results/metrics.md        人读汇总（简历那三行就从这儿抄）

## 四个指标的确切口径（面试会追问"怎么测的、样本多少"）

1. **建模成功率** = 解析出的模型最优值与参考最优值相符的题数 / 该族题数。
   口径：|obj_parsed - obj_ref| <= 1e-6 * max(1,|obj_ref|)。
   分族统计，**绝不给合并平均**（30 道超纲题会污染数字，合并即自欺）。
   另给更严的"结构一致率"：变量集/目标系数/约束集合逐一相等（忽略命名与顺序）。
2. **求解成功率** = 求解器返回 Optimal 的模型数 / 送进求解器的模型数（含解析失败的题不计入分母，
   另报"送解率"）。
3. **校验拦截率** = 错误注入 harness 中被报警的畸形模型 / 注入总数，**按错误类型分列**，
   并附**误报率**（对正确模型报警的比例 —— 拦得越多但误报也高是耍流氓）。
4. **端到端延迟** = 解析→校验→求解→忠实性 全链路单题耗时，报 P50/P95/最大值。
5. **错误自恢复率** = 在被硬拦下的注入里，⑤修复环把模型**修回参考最优值**的比例。
   口径刻意收紧：分母只含"已被硬拦"的样本（拦都拦不住谈不上修），判据是修复后
   重新求解的目标值与 ref_optimum 相符，不是"跑通没报错"。
   漏检样本不进分母，但报告里单独点出——连报警都没有，是更严重的失效。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opt_agent.agent import repair                        # noqa: E402
from opt_agent.builder import solve                       # noqa: E402
from opt_agent.grounding import check_grounding          # noqa: E402
from opt_agent.bridge import parse_bridge                  # noqa: E402
from opt_agent.parsers import parse_llm                  # noqa: E402
from opt_agent.rule_parser import parse_rule             # noqa: E402
from opt_agent.schema import ProblemSpec, objective_value  # noqa: E402
from opt_agent.validator import validate                 # noqa: E402

from .dataset import build_dataset                        # noqa: E402

REL_TOL = 1e-6


# ============================================================ 结构比对
def _norm_spec(spec: ProblemSpec) -> dict:
    """归一化成可比对形态：忽略变量名之外的命名、约束顺序、系数键序。"""
    cons = sorted((tuple(sorted(c.coefficients.items())), c.sense, round(c.rhs, 9))
                  for c in spec.constraints)
    return {"sense": spec.sense,
            "vars": sorted((v.name, v.type, v.lower, v.upper) for v in spec.variables),
            "obj": tuple(sorted((k, round(v, 9)) for k, v in spec.objective.items())),
            "cons": cons}


def _obj_close(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(1.0, abs(b))


# ============================================================ ① 解析评测
def eval_parsing(items, backend: str) -> tuple[list[dict], dict]:
    per, lat = [], []
    for it in items:
        t0 = time.perf_counter()
        if backend == "llm":
            pr = parse_llm(it.text)
        elif backend == "bridge":
            # 带 item_id：每次调用的原始回复落盘 results/bridge_raw/，
            # 于是"撞额度就断"变成"跑到哪步留到哪步"，重跑命中缓存也不再烧额度。
            pr = parse_bridge(it.text, item_id=it.id)
        elif backend == "rule":
            pr = parse_rule(it.text)
        else:
            raise ValueError(backend)
        rec = {"id": it.id, "family": it.family, "parsed": pr.ok, "err": pr.error,
               "solved": False, "model_ok": False, "struct_ok": False,
               "obj_parsed": None, "obj_ref": round(it.ref_optimum, 6),
               "blocked_by_validator": False, "grounding_flags": []}
        if pr.ok and pr.spec is not None:
            res = solve(pr.spec)
            rec["solved"] = res.ok
            if res.ok:
                rec["obj_parsed"] = round(res.objective_value, 6)
                rec["model_ok"] = _obj_close(res.objective_value, it.ref_optimum)
                rec["struct_ok"] = _norm_spec(pr.spec) == _norm_spec(ProblemSpec.from_dict(it.ref))
            else:
                v = validate(pr.spec, res)
                rec["blocked_by_validator"] = bool(v.blocking_codes)
            g = check_grounding(pr.spec, it.text)
            rec["grounding_flags"] = [i.code for i in g.issues]
        # 延迟口径：真调后端要用 pr.latency_sec。用 harness 自己圈的墙上时间会骗人 ——
        # bridge 命中 results/bridge_raw/ 缓存时那一圈只有十几毫秒，
        # 拿它报出去就成了"LLM 解析 18ms"，而真实一发是 140s。缓存记录里存的
        # 是首次真实调用的耗时，所以重跑不改变延迟数字。
        lat.append(pr.latency_sec if backend in ("llm", "bridge") and pr.latency_sec
                   else time.perf_counter() - t0)
        per.append(rec)
        if backend != "rule":
            # 非确定性后端要逐题打点：一批要跑一个多小时，没有进度流水就无从判断它是活着还是卡死
            print(f"  [{len(per):3d}/{len(items)}] {it.id} {it.family:9s} parsed={pr.ok} "
                  f"model_ok={rec['model_ok']} obj={rec['obj_parsed']} ref={rec['obj_ref']} "
                  f"{round(lat[-1], 1)}s", flush=True)
    return per, lat


def summarize_parsing(per: list[dict], items_by_id: dict) -> dict:
    fams: dict[str, dict] = {}
    for r in per:
        d = fams.setdefault(r["family"], {"n": 0, "parsed": 0, "solved": 0, "model_ok": 0,
                                          "struct_ok": 0, "rule_should": 0})
        d["n"] += 1
        d["parsed"] += int(r["parsed"])
        d["solved"] += int(r["solved"])
        d["model_ok"] += int(r["model_ok"])
        d["struct_ok"] += int(r["struct_ok"])
        d["rule_should"] += int(items_by_id[r["id"]].rule_parseable)
    out = {}
    for f, d in fams.items():
        n = d["n"]
        out[f] = {**d,
                  "建模成功率_pct": round(100.0 * d["model_ok"] / n, 1),
                  "结构一致率_pct": round(100.0 * d["struct_ok"] / n, 1),
                  "求解成功率_pct": round(100.0 * d["solved"] / max(1, d["parsed"]), 1)}
    return out


# ============================================================ ③ 错误注入 harness
#: 注入类型 -> 说明。刻意覆盖"自洽但错题"这一族：它们才决定拦截率的真实上限。
MUTATORS = {
    "sense_flip":   "把某条 <= 约束翻成 >=（模型常仍自洽，只是答非所问）",
    "obj_coeff_x10": "目标系数放大 10 倍（系数抄错的典型形态）",
    "coeff_swap":   "同一约束内两个活动系数互换（张冠李戴）",
    "drop_constraint": "删掉一条约束（整条约束丢失）",
    "rhs_sign":     "rhs 取反（单位/方向理解错）",
    "integrality_relax": "integer 降成 continuous（离散性丢失）",
    "phantom_var":  "约束引用未声明变量（典型幻觉）",
    "bound_drop":   "去掉非负下界（漏建模）",
}


def mutate(ref: ProblemSpec, kind: str, rng_seed: int) -> tuple[ProblemSpec | None, bool]:
    """在参考模型上注入一类错。返回 (畸形模型, 是否"真改变"了模型)。"""
    import copy
    # 必须 deepcopy：ProblemSpec.to_dict() 是浅拷贝，objective/coefficients 这些嵌套 dict
    # 与 spec 本体共享。上一版直接改 to_dict() 的结果，phantom_var 把 "ZZZ" 写进了**参考模型本身**，
    # 污染顺着同一个 ref 对象流向后续每一种注入 —— 25 条 bound_drop 因此被误记为"schema 拒收"，
    # 拦截率虚高。这类跨用例状态泄漏，单条测试永远发现不了，只有跑完看归因分布才会露馅。
    d = copy.deepcopy(ref.to_dict())
    cons, varsn = d["constraints"], d["variables"]
    if kind == "sense_flip":
        if not cons:
            return None, False
        c = cons[0]
        c["sense"] = ">=" if c["sense"] == "<=" else "<="
        if c["sense"] == "==":
            return None, False
    elif kind == "obj_coeff_x10":
        if not d["objective"]:
            return None, False
        k = next(iter(d["objective"]))
        d["objective"][k] = d["objective"][k] * 10.0
    elif kind == "coeff_swap":
        target = next((c for c in cons if len(c["coefficients"]) >= 2), None)
        if target is None:
            return None, False
        keys = list(target["coefficients"])
        target["coefficients"][keys[0]], target["coefficients"][keys[1]] = \
            target["coefficients"][keys[1]], target["coefficients"][keys[0]]
    elif kind == "drop_constraint":
        if len(cons) < 2:
            return None, False
        del cons[len(cons) - 1]
    elif kind == "rhs_sign":
        if not cons:
            return None, False
        cons[0]["rhs"] = -abs(cons[0]["rhs"])
    elif kind == "integrality_relax":
        target = next((v for v in varsn if v["type"] == "integer"), None)
        if target is None:
            return None, False
        target["type"] = "continuous"
    elif kind == "phantom_var":
        if not cons:
            return None, False
        cons[0]["coefficients"]["ZZZ"] = 1.0
    elif kind == "bound_drop":
        target = next((v for v in varsn if v.get("lower") == 0), None)
        if target is None:
            return None, False
        target["lower"] = None
    try:
        spec = ProblemSpec.from_dict(d)
    except (ValueError, KeyError):
        # phantom_var 会被结构层直接拒收 —— 这本身就是"拦截"，但要记成结构拦截而非静默失败
        return None, True
    changed = _norm_spec(spec) != _norm_spec(ref)
    return spec, changed


def attempt_repair(spec: ProblemSpec, text: str, max_rounds: int = 3):
    """⑤修复环：报警→定点修→重解，直到没有 blocking 或修不动为止。

    返回 (最后一次求解结果, 用掉的轮次, 动作轨迹)。与 run_agent 的区别是这里
    **不从解析重来**：harness 要给的是"给定这个坏模型，能不能修回去"的纯修复能力，
    把解析重新跑一遍会把两层能力混成一个数字。
    """
    traj: list[list[str]] = []
    res = solve(spec)
    r = 0
    for r in range(max_rounds):
        v, g = validate(spec, res), check_grounding(spec, text)
        blocking = list(v.blocking_codes) + [i.code for i in g.issues if i.severity == "blocking"]
        if not blocking:
            break
        acts = repair(spec, text, v, g)
        if not acts:
            break
        traj.append(acts)
        res = solve(spec)
    return res, r, traj


def eval_injection(items, limit_per_type: int = 25, seed: int = 7) -> tuple[list[dict], dict]:
    """对每题的参考模型逐类注入错误，跑校验层，统计拦截/告警/漏检 + 正确模型的误报。"""
    recs, fp = [], {"n": 0, "flagged_blocking": 0, "flagged_warning": 0}
    pool = [it for it in items if it.rule_parseable or True]
    per_type_count = {k: 0 for k in MUTATORS}
    rng_i = 0
    for it in pool:
        ref = ProblemSpec.from_dict(it.ref)
        # ---- 误报对照：正确模型必须不被报警
        res = solve(ref)
        g = check_grounding(ref, it.text)
        fp["n"] += 1
        fp["flagged_blocking"] += int(bool(validate(ref, res).blocking_codes
                                           or [i for i in g.issues if i.severity == "blocking"]))
        fp["flagged_warning"] += int(bool([i for i in g.issues if i.severity == "warning"]))
        # ---- 注入
        for kind in MUTATORS:
            if per_type_count[kind] >= limit_per_type:
                continue
            spec, changed = mutate(ref, kind, rng_i)
            rng_i += 1
            if spec is None and changed:
                # mutate 约定：(None, True) = 结构层(schema)直接拒收 —— 这本身就是拦截，
                # 必须登记为 caught，不能当成"没注入成功"跳过（第一版就在这里漏了 phantom_var）。
                recs.append({"id": it.id, "family": it.family, "mut": kind,
                             "outcome": "caught", "layer": "schema", "codes": ["SCHEMA_REJECTED"]})
                per_type_count[kind] += 1
                continue
            if spec is None:
                continue
            per_type_count[kind] += 1
            mres = solve(spec)
            v = validate(spec, mres)
            gg = check_grounding(spec, it.text)
            blocking = list(v.blocking_codes) + [i.code for i in gg.issues if i.severity == "blocking"]
            warning = [i.code for i in v.issues if i.severity == "warning"] + \
                      [i.code for i in gg.issues if i.severity == "warning"]
            outcome = "caught" if blocking else ("warned" if warning else "missed")
            rec = {"id": it.id, "family": it.family, "mut": kind, "outcome": outcome,
                   "layer": "validator" if v.blocking_codes else ("grounding" if blocking else "solver"),
                   "codes": blocking + warning}
            # ---- 只有被硬拦下的样本才进"自恢复"分母；漏检的连报警都没有，无从修起
            if outcome == "caught":
                rres, rrounds, traj = attempt_repair(spec, it.text)
                rec["repair_rounds"] = rrounds
                rec["repaired_clean"] = not rres.error
                rec["recovered"] = bool(rres.ok and it.ref_optimum is not None
                                        and _obj_close(rres.objective_value, it.ref_optimum))
                rec["repair_actions"] = [a for step in traj for a in step][:4]
            recs.append(rec)
    by_type: dict[str, dict] = {}
    for r in recs:
        d = by_type.setdefault(r["mut"], {"n": 0, "caught": 0, "warned": 0, "missed": 0,
                                          "可修样本": 0, "自恢复": 0})
        d["n"] += 1
        d[r["outcome"]] += 1
        if "recovered" in r:            # schema 层拒收的样本没有 spec，修不了，不进分母
            d["可修样本"] += 1
            d["自恢复"] += int(r["recovered"])
    summary = {k: {**v, "硬拦截率_pct": round(100.0 * v["caught"] / max(1, v["n"]), 1),
                   "拦或警率_pct": round(100.0 * (v["caught"] + v["warned"]) / max(1, v["n"]), 1),
                   "漏检率_pct": round(100.0 * v["missed"] / max(1, v["n"]), 1),
                   "自恢复率_pct": round(100.0 * v["自恢复"] / max(1, v["可修样本"]), 1),
                   "说明": MUTATORS[k]}
               for k, v in by_type.items()}
    total = len(recs)
    overall = {"注入总数": total,
               "硬拦截": sum(1 for r in recs if r["outcome"] == "caught"),
               "告警": sum(1 for r in recs if r["outcome"] == "warned"),
               "漏检": sum(1 for r in recs if r["outcome"] == "missed"),
               "硬拦截率_pct": round(100.0 * sum(1 for r in recs if r["outcome"] == "caught") / max(1, total), 1),
               "拦或警率_pct": round(100.0 * sum(1 for r in recs if r["outcome"] != "missed") / max(1, total), 1),
               "可修样本": sum(1 for r in recs if "recovered" in r),
               "自恢复": sum(1 for r in recs if r.get("recovered")),
               "自恢复率_pct": round(100.0 * sum(1 for r in recs if r.get("recovered"))
                                    / max(1, sum(1 for r in recs if "recovered" in r)), 1),
               "平均修复轮次": round(statistics.mean([r["repair_rounds"] + 1 for r in recs
                                                    if "repair_rounds" in r]), 2),
               "正确模型误报数": fp["n"],
               "正确模型误报_blocking": fp["flagged_blocking"],
               "正确模型误报率_pct": round(100.0 * fp["flagged_blocking"] / max(1, fp["n"]), 1),
               "正确模型告警率_pct": round(100.0 * fp["flagged_warning"] / max(1, fp["n"]), 1)}
    return recs, {"by_type": summary, "overall": overall}


# ============================================================ 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="rule", choices=["rule", "llm", "bridge", "both"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用）")
    ap.add_argument("--only-families", default="", help="逗号分隔题型族白名单（bridge 补测只跑文法外族）")
    ap.add_argument("--only-ids", default="", help="逗号分隔题目 id 白名单；族+id 同时给则取交集")
    ap.add_argument("--skip-injection", action="store_true", help="只跑解析，不重跑注入 harness")
    args = ap.parse_args(argv)

    items = build_dataset()
    if args.only_families:
        keep = {f.strip() for f in args.only_families.split(",") if f.strip()}
        items = [it for it in items if it.family in keep]
    if args.only_ids:
        # id 白名单：一次调用里混跑"文法外 30 题 + 文法内对照 10 题"。
        # 分成两次调用会让第二次的 payload[bridge] 覆盖掉第一次的逐题明细，
        # 所以必须一把跑完，分数才在同一个分母上。
        keep2 = {i.strip() for i in args.only_ids.split(",") if i.strip()}
        items = [it for it in items if it.id in keep2]
    if args.limit:
        items = items[:args.limit]
    by_id = {it.id: it for it in items}
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    mpath = out_dir / "metrics.json"

    payload: dict = {"n_items": len(items), "families": {f: {"n": sum(1 for i in items if i.family == f),
                                                            "rule_parseable": sum(1 for i in items if i.family == f and i.rule_parseable)}
                                                       for f in sorted({i.family for i in items})}}
    # **增量合并**：metrics.json 是简历数字的唯一证据源。跑 bridge 补测时绝不能把已入库的
    # rule 分数冲掉；而按题型子集跑时，n_items/families 这两个全量口径也不能被子集值覆盖
    # —— 分母一变，"70/100"就会莫名其妙变成"70/30"。
    if mpath.exists():
        prev = json.loads(mpath.read_text(encoding="utf-8"))
        for b in ("rule", "llm", "bridge", "injection"):
            if b in prev:
                payload.setdefault(b, prev[b])
        payload["n_items"] = max(payload["n_items"], prev.get("n_items", 0))
        payload["families"] = prev.get("families", payload["families"])
        payload["dataset_total"] = {"n_items": prev.get("n_items", 0),
                                    "families": prev.get("families", {})}
    backends = ["rule", "llm"] if args.backend == "both" else [args.backend]
    for b in backends:
        per, lat = eval_parsing(items, b)
        payload[b] = {"per_item": per, "summary": summarize_parsing(per, by_id),
                      # 跑分子集要自己声明口径：bridge 只补测文法外题型，
                      # 不写清楚的话读者会拿它的分数去和 rule 的 100 题分数直接比。
                      "scored_on": {"n": len(items), "families": sorted({i.family for i in items})},
                      "latency_ms": {"p50": round(statistics.median(lat) * 1000, 2),
                                     "p95": round(statistics.quantiles(lat, n=20)[18] * 1000, 2) if len(lat) >= 2 else None,
                                     "max": round(max(lat) * 1000, 2),
                                     "mean": round(statistics.fmean(lat) * 1000, 2),
                                     "n": len(lat)}}
        print(f"[{b}] 建模成功 {sum(r['model_ok'] for r in per)}/{len(per)}  延迟p50 {payload[b]['latency_ms']['p50']}ms")
    if args.skip_injection:
        print("[injection] 跳过重跑（--skip-injection），沿用库内既有注入结果")
    else:
        recs, inj = eval_injection(items)
        # 逐条注入明细必须落盘：拦截率要能回答"哪一类错、被哪一层、以什么 code 拦下"，
        # 只留一个百分比等于没留（面试官追问即崩）。
        inj["records"] = recs
        payload["injection"] = inj
        print(f"[injection] 注入 {inj['overall']['注入总数']}  硬拦 {inj['overall']['硬拦截']}  "
              f"告警 {inj['overall']['告警']}  漏检 {inj['overall']['漏检']}  "
              f"误报率 {inj['overall']['正确模型误报率_pct']}%")

    mpath.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已写 {mpath}（本次跑分后端：{'、'.join(backends)}；"
          f"注入记录 {len(payload.get('injection', {}).get('records', []))} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
