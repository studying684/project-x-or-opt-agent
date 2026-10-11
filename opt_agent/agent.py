"""⑤ ReAct 自修正环：解析 → 求解 → 校验 → 忠实性 → 定点回修 → 重来。

## 为什么不是"让 LLM 再试一次"

LLM 重采样的问题是**不可归因**：这一轮为什么错、下一轮为什么对，全说不清。
本模块的修正是**证据驱动**的：每个动作都由上一轮某个 Issue 的 evidence 字段决定，
没有对应证据就不动手（宁可返回失败并给出诊断，也不"猜一个更像的模型"）。
所以每条 AgentResult 都带着 attempts 轨迹，能一句话说清"第 2 轮把 res_1 的 <= 改回 >="。

## 能自动修的五类（都有对应的确定性证据）

| 触发 code | 修复动作 | 证据来自 |
|---|---|---|
| MISSING_NONNEGATIVITY | 补 lower=0 | validator |
| GROUNDING_SENSE_MISMATCH(反转) | sense 改成原文方向词要求的 | grounding.evidence.expected |
| GROUNDING_PHANTOM_NUMBER | 在原文数字里找 10 倍/100 倍/反号的**唯一**候选替换 | grounding.evidence.phantom ∩ text |
| GROUNDING_COEFF_ANCHOR_MISMATCH | 按"数字归属"在本约束内重排系数（全排列找唯一完美指配） | grounding._num_owners |
| GROUNDING_INTEGRALITY_HINT | continuous → integer | 原文离散量词 |

## 修不了的两类（如实返回失败）

- 解析层就没吃下题干（文法外题型）：只能升级到 llm 后端，rule 侧无从补数字。
- 模型不可行/无界且没有可指认的方向或系数错误：这**可能本来就是题意**（约束真的互斥），
  自动放宽等于篡改题目。这里只做冲突诊断（见 diagnose_infeasible）交给人判断。
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

from .builder import SolveResult, solve
from .grounding import GroundingReport, _num_owners, check_grounding, extract_numbers
from .parsers import ParseResult, parse_llm
from .rule_parser import parse_rule
from .schema import ProblemSpec
from .validator import ValidationReport, validate


@dataclass
class Attempt:
    round: int
    blocking: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)


@dataclass
class AgentResult:
    ok: bool
    spec: ProblemSpec | None = None
    result: SolveResult | None = None
    validation: ValidationReport | None = None
    grounding: GroundingReport | None = None
    backend: str = "rule"
    attempts: list[Attempt] = field(default_factory=list)
    escalated: bool = False
    diagnosis: str = ""
    error: str = ""
    latency_sec: float = 0.0

    @property
    def rounds(self) -> int:
        return len(self.attempts)


# ============================================================ 定点修复
def repair(spec: ProblemSpec, text: str, v: ValidationReport, g: GroundingReport) -> list[str]:
    """按上一轮的 Issue 做**有证据的**修改，返回动作列表（空 = 无可修项）。"""
    actions: list[str] = []
    text_nums = extract_numbers(text)
    issues = v.issues + g.issues

    for it in issues:
        if it.code == "MISSING_NONNEGATIVITY":
            var = spec.variable(it.evidence.get("var", ""))
            if var is not None and var.lower is None:
                var.lower = 0.0
                actions.append(f"补下界: {var.name} >= 0")

        elif it.code == "GROUNDING_SENSE_MISMATCH" and it.evidence.get("reversal"):
            cs = next((c for c in spec.constraints if c.name == it.evidence.get("constraint")), None)
            want = it.evidence.get("expected")
            if cs is not None and want in ("<=", ">=", "=="):
                actions.append(f"方向回修: {cs.name} {cs.sense} -> {want}（原文『{it.evidence.get('sentence','')}』）")
                cs.sense = want

        elif it.code == "GROUNDING_PHANTOM_NUMBER":
            for p in it.evidence.get("phantom", []):
                cands = {c for c in (p / 10.0, p * 10.0, p / 100.0, p * 100.0, -p, abs(p))
                         if any(abs(c - t) <= 1e-9 for t in text_nums)}
                if len(cands) != 1:
                    continue      # 候选不唯一就不动 —— 猜出来的修法比不修更坏
                fix = cands.pop()
                for k, val in list(spec.objective.items()):
                    if abs(val - p) <= 1e-9:
                        spec.objective[k] = fix
                        actions.append(f"目标系数 {k}: {p} -> {fix}（原文只有 {fix}）")
                for cs in spec.constraints:
                    if abs(cs.rhs - p) <= 1e-9:
                        cs.rhs = fix
                        actions.append(f"约束 {cs.name} 右端 {p} -> {fix}")
                    for k, val in list(cs.coefficients.items()):
                        if abs(val - p) <= 1e-9:
                            cs.coefficients[k] = fix
                            actions.append(f"约束 {cs.name} 系数 {k}: {p} -> {fix}")

        elif it.code == "GROUNDING_COEFF_ANCHOR_MISMATCH":
            where = it.evidence.get("constraint")
            target = (next((c for c in spec.constraints if c.name == where), None)
                      if where else None)
            if target is not None:
                new = _perfect_reattribution(target.coefficients, text)
                if new:
                    actions.append(f"系数归属重排 {target.name}: "
                                   + ", ".join(f"{k} {target.coefficients[k]}->{new[k]}" for k in new))
                    target.coefficients = new

        elif it.code == "GROUNDING_INTEGRALITY_HINT":
            var = spec.variable(it.evidence.get("var", ""))
            if var is not None and var.type == "continuous":
                var.type = "integer"
                actions.append(f"离散性回修: {var.name} continuous -> integer")

        elif it.code == "MODEL_UNBOUNDED":
            # 无界最常见的成因就是"漏了非负下界"：目标系数为正、变量可自由取负，
            # 另一侧的 <= 约束反而被解开。这里只补那些**确实没有下界且目标系数为正**的变量，
            # 补完仍无界就交给下一轮/人工，不靠加假上界把数字糊过去。
            for v_ in spec.variables:
                if v_.lower is None and v_.type != "binary" and spec.objective.get(v_.name, 0) > 0:
                    v_.lower = 0.0
                    actions.append(f"补下界(无界回修): {v_.name} >= 0（原文是产出/用量，本不该取负）")

    return actions


def _perfect_reattribution(assign: dict[str, float], text: str) -> dict[str, float] | None:
    """在**同一份系数表**内按"数字归属"重排：只有存在唯一完美指配时才返回新表。

    指配不唯一（或系数里有重复值）就返回 None —— 原文不足以判定归属时，
    修复器必须收手，这正是它和"让模型再试一次"的区别。
    """
    keys = list(assign)
    vals = list(assign.values())
    if len(keys) < 2 or len(set(vals)) != len(vals):
        return None
    owners = _num_owners(text, keys)
    allowed = {i: {j for j, val in enumerate(vals) if keys[i] in owners.get(val, set())}
               for i in range(len(keys))}
    good = [p for p in itertools.permutations(range(len(vals)))
            if all(p[i] in allowed[i] for i in range(len(keys)))]
    if len(good) != 1:
        return None
    p = good[0]
    if all(p[i] == i for i in range(len(keys))):
        return None
    return {keys[i]: vals[p[i]] for i in range(len(keys))}


# ============================================================ 不可行诊断
def diagnose_infeasible(spec: ProblemSpec) -> list[str]:
    """逐条摘掉约束看哪一摘就可行了 —— 给出"冲突约束候选"，而不是悄悄放宽。"""
    culprits: list[str] = []
    for cs in list(spec.constraints):
        probe = ProblemSpec.from_dict(spec.to_dict())
        probe.constraints = [c for c in probe.constraints if c.name != cs.name]
        if solve(probe).ok:
            culprits.append(cs.name)
    return culprits


# ============================================================ 主循环
def run_agent(text: str, *, backend: str = "rule", max_rounds: int = 3,
              escalate: bool = True) -> AgentResult:
    t0 = time.perf_counter()
    pr: ParseResult = parse_rule(text) if backend == "rule" else parse_llm(text)
    out = AgentResult(ok=False, backend=pr.backend)
    if not pr.ok and escalate and backend == "rule":
        pr = parse_llm(text)
        out.escalated = True
    if not pr.ok:
        out.error = pr.error or "解析失败"
        out.latency_sec = time.perf_counter() - t0
        return out

    spec = pr.spec
    assert spec is not None
    for r in range(max_rounds):
        res = solve(spec)
        v, g = validate(spec, res), check_grounding(spec, text)
        att = Attempt(round=r, blocking=list(v.blocking_codes) + g.blocking_codes,
                      warnings=[i.code for i in v.issues + g.issues if i.code not in v.blocking_codes + g.blocking_codes])
        out.attempts, out.spec, out.result, out.validation, out.grounding = \
            out.attempts + [att], spec, res, v, g
        if not att.blocking:
            out.ok, out.latency_sec = True, time.perf_counter() - t0
            return out
        acts = repair(spec, text, v, g)
        att.actions = acts
        if not acts:
            if res.status == "Infeasible":
                cul = diagnose_infeasible(spec)
                out.diagnosis = (f"模型不可行；摘掉这些约束之一即可恢复可行：{cul}。"
                                 "是否为题意本身的冲突，需人工确认，不自动放宽。") if cul else "模型不可行，且无可指认的定向修复点"
            elif res.status == "Unbounded":
                out.diagnosis = "模型无界：原文缺少必要上界，不能凭空补一个数"
            if escalate and out.backend == "rule" and backend == "rule":
                fb = [f"{i.code}: {i.message}" for i in v.issues + g.issues if i.severity == "blocking"]
                retry = parse_llm(text, feedback=fb)
                if retry.ok and retry.spec is not None:
                    spec, out.backend, out.escalated = retry.spec, "llm", True
                    continue
            out.error = "无法在预算轮次内完成有证据的修复: " + ", ".join(att.blocking)
            break
    out.latency_sec = time.perf_counter() - t0
    return out
