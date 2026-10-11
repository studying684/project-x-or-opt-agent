"""④解校验层 —— 本项目的差异化核心。

要解决的问题：LLM 把自然语言翻成数学模型时一定会犯错（漏非负、约束方向写反、
系数抄错、变量张冠李戴）。求解器**不会**告诉你模型写错了 —— 它忠实地求解你给它的那个
（可能错得离谱的）模型，然后返回一个 "Optimal"。这个 "Optimal" 就是幻觉的温床。

所以校验层做的是两件正交的事：
  A. 内部一致性：解是否真满足模型（约束/界/整数性/目标重算）—— 拦"求解与报告不一致"
  B. 数学合理性：解与模型是否满足最优性条件（互补松弛）—— 拦"声称最优但其实不是"

A 类错任何工具都能查；B 类是 LP 对偶理论的直接应用，也是本项目跟"套壳 Agent"的区别。

每条检查产出一个 Issue(code, severity, message, evidence)，
severity 决定 ReAct 循环是"必须回修"还是"仅告警"。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .builder import SolveResult
from .schema import ProblemSpec, DEFAULT_TOL, objective_value

SEV_BLOCKING = "blocking"   # 必须回修：模型/解在数学上站不住
SEV_WARNING = "warning"     # 仅告警：可疑但不必然错


@dataclass
class Issue:
    code: str
    severity: str
    message: str
    evidence: dict = field(default_factory=dict)


@dataclass
class ValidationReport:
    """校验层总产出。passed = 无 blocking 级问题。"""

    issues: list[Issue] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not [i for i in self.issues if i.severity == SEV_BLOCKING]

    @property
    def blocking_codes(self) -> list[str]:
        return [i.code for i in self.issues if i.severity == SEV_BLOCKING]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "blocking": self.blocking_codes,
            "issues": [{"code": i.code, "severity": i.severity, "message": i.message, "evidence": i.evidence}
                       for i in self.issues],
        }


# ============================================================ 对外主入口
def validate(spec: ProblemSpec, result: SolveResult, tol: float = DEFAULT_TOL) -> ValidationReport:
    """对一个 (模型, 解) 对跑全套校验。"""
    rep = ValidationReport()

    # 非 Optimal 的情况：不是"解错了"，是"模型本身不可行/无界" —— 单独成类，供修复层分辨
    if not result.ok:
        rep.checks_run.append("solve_status")
        if result.status == "Infeasible":
            rep.issues.append(Issue("MODEL_INFEASIBLE", SEV_BLOCKING,
                                    "模型无可行解：约束相互矛盾或界设置冲突", {"status": result.status}))
        elif result.status == "Unbounded":
            rep.issues.append(Issue("MODEL_UNBOUNDED", SEV_BLOCKING,
                                    "模型无界：多半漏了资源上限或变量上界", {"status": result.status}))
        else:
            rep.issues.append(Issue("SOLVE_FAILED", SEV_BLOCKING,
                                    f"求解未成功：{result.status} {result.error}", {"status": result.status}))
        return rep

    _check_bounds(spec, result, rep, tol)
    _check_integrality(spec, result, rep, tol)
    _check_constraints(spec, result, rep, tol)
    _check_objective_consistency(spec, result, rep, tol)
    _check_missing_nonnegativity(spec, rep)
    _check_complementary_slackness(spec, result, rep, tol)
    return rep


# ============================================================ A 类：内部一致性
def _check_constraints(spec: ProblemSpec, result: SolveResult, rep: ValidationReport, tol: float) -> None:
    """约束满足复检：把解代回每一个约束，逐条比对 LHS 与 RHS。"""
    rep.checks_run.append("constraint_satisfaction")
    for cs in spec.constraints:
        lhs = sum(coef * result.solution.get(nm, 0.0) for nm, coef in cs.coefficients.items())
        resid = lhs - cs.rhs
        if cs.sense == "<=":
            bad = resid > tol
        elif cs.sense == ">=":
            bad = -resid > tol
        else:  # "=="：两侧都要查，用绝对偏差
            bad = abs(resid) > tol
        if bad:
            rep.issues.append(Issue(
                "CONSTRAINT_VIOLATED", SEV_BLOCKING,
                f"约束 {cs.name} 被违反：LHS={lhs:.6g} {cs.sense} RHS={cs.rhs:.6g}",
                {"constraint": cs.name, "lhs": lhs, "sense": cs.sense, "rhs": cs.rhs, "residual": resid}))


def _check_bounds(spec: ProblemSpec, result: SolveResult, rep: ValidationReport, tol: float) -> None:
    rep.checks_run.append("variable_bounds")
    for v in spec.variables:
        val = result.solution.get(v.name, 0.0)
        if v.lower is not None and val < v.lower - tol:
            rep.issues.append(Issue("BOUND_VIOLATED", SEV_BLOCKING,
                                    f"变量 {v.name}={val:.6g} 低于下界 {v.lower:.6g}",
                                    {"var": v.name, "value": val, "bound": v.lower, "side": "lower"}))
        if v.upper is not None and val > v.upper + tol:
            rep.issues.append(Issue("BOUND_VIOLATED", SEV_BLOCKING,
                                    f"变量 {v.name}={val:.6g} 高于上界 {v.upper:.6g}",
                                    {"var": v.name, "value": val, "bound": v.upper, "side": "upper"}))


def _check_integrality(spec: ProblemSpec, result: SolveResult, rep: ValidationReport, tol: float) -> None:
    """整数性校验：求解器返回 x=3.7 却标 Integer 是真实故障形态（容差/松弛被误开）。"""
    rep.checks_run.append("integrality")
    for v in spec.variables:
        if v.type == "continuous":
            continue
        val = result.solution.get(v.name, 0.0)
        gap = abs(val - round(val))
        if gap > max(tol, 1e-4):   # 整数容差比浮点容差宽，是求解器数值性质决定的口径
            rep.issues.append(Issue("INTEGRALITY_VIOLATED", SEV_BLOCKING,
                                    f"变量 {v.name} 声明为 {v.type}，却取到 {val:.6f}",
                                    {"var": v.name, "value": val, "gap": gap}))
        if v.type == "binary" and not (abs(val) < 1e-4 or abs(val - 1) < 1e-4):
            rep.issues.append(Issue("BINARY_VALUE_INVALID", SEV_BLOCKING,
                                    f"binary 变量 {v.name} 取到 {val:.6f}（非 0/1）",
                                    {"var": v.name, "value": val}))


def _check_objective_consistency(spec: ProblemSpec, result: SolveResult, rep: ValidationReport, tol: float) -> None:
    """目标值交叉验证：用解重算目标，跟求解器报告值比对。不一致 = 建模层与求解层口径漂了。"""
    rep.checks_run.append("objective_consistency")
    recomputed = objective_value(spec, result.solution)
    reported = result.objective_value
    if reported is None:
        rep.issues.append(Issue("OBJECTIVE_MISSING", SEV_BLOCKING, "求解结果没有目标值", {}))
        return
    scale = max(1.0, abs(reported), abs(recomputed))
    if abs(recomputed - reported) / scale > tol:
        rep.issues.append(Issue("OBJECTIVE_MISMATCH", SEV_BLOCKING,
                                f"目标值不一致：重算={recomputed:.6g} 报告={reported:.6g}",
                                {"recomputed": recomputed, "reported": reported}))


def _check_missing_nonnegativity(spec: ProblemSpec, rep: ValidationReport) -> None:
    """LLM 最高频的一类建模错：忘了写非负。

    生产量/人数/批量这类变量天然 >=0。若变量没有下界且目标里系数为正、又是 maximize，
    解出负值不违反模型，但违反题意 —— 这类错 A 类检查抓不到（数学上自洽），
    必须靠"语义启发"补一刀，标 warning 交回修环节判断。
    """
    rep.checks_run.append("nonnegativity_heuristic")
    for v in spec.variables:
        if v.lower is None and v.type != "binary" and v.name in spec.objective:
            coef = spec.objective[v.name]
            if spec.sense == "maximize" and coef > 0:
                rep.issues.append(Issue(
                    "MISSING_NONNEGATIVITY", SEV_WARNING,
                    f"变量 {v.name} 无下界且目标系数为正（maximize），可能漏写非负约束",
                    {"var": v.name, "coef": coef}))


# ============================================================ B 类：最优性条件
def _check_complementary_slackness(spec: ProblemSpec, result: SolveResult, rep: ValidationReport,
                                   tol: float) -> None:
    """互补松弛条件校验（LP 专属，本项目最硬的数学护栏）。

    LP 对偶理论：x* 与对偶 y* 最优 <=> 对每个约束 j，y_j * (b_j - a_j x*) = 0。
    即"影子价格非零的约束必须取等（tight）；未取等的松弛约束影子价格必须为 0"。

    为什么这条值钱：它能抓到"解满足了所有约束、但并不是最优解"这一类情况 ——
    这是纯可行性检查（A 类）原理上抓不到的盲区。而它只需要模型 + 解 + 对偶值，
    不需要参考答案，所以能在真实使用场景里工作（评测集里没有 ground truth 的题也受保护）。
    """
    rep.checks_run.append("complementary_slackness")
    if spec.is_integer or not result.duals:
        return  # 整数模型无对偶口径，跳过而不是硬算
    for cs in spec.constraints:
        if cs.name not in result.duals:
            continue
        dual = result.duals[cs.name]
        lhs = sum(coef * result.solution.get(nm, 0.0) for nm, coef in cs.coefficients.items())
        slack = abs(lhs - cs.rhs)
        if abs(dual) > 1e-5 and slack > 1e-5:
            rep.issues.append(Issue(
                "COMPLEMENTARITY_VIOLATED", SEV_BLOCKING,
                f"互补松弛被破坏：约束 {cs.name} 影子价格={dual:.6g} 却松弛 {slack:.6g}",
                {"constraint": cs.name, "dual": dual, "slack": slack}))
