"""②建模模板层 + ③求解层：ProblemSpec -> PuLP 模型 -> 解。

为什么拆成"建模"与"求解"两步：
  * 建模层负责把抽象结构落成求解器可消费的形式，并处理 LP/MIP 的口径差异
    （整数变量的界约定、binary 不含 lowBound/upBound 等）；
  * 求解层只管调用与取数。失败原因（不可行 / 无界 / 求解器异常）必须能被上层
    **区分对待** —— ReAct 循环对"模型题意写错了"和"求解器没跑出来"的修法是两回事。

最重要的一条分工：本模块**只保证"模型按它自己写的算出来了"，不保证"模型忠实于题意"**。
后者是 validator.py（④解校验层）的职责。这条边界是整个项目架构的命门。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import pulp

from .schema import ProblemSpec

#: 求解器优先级：HiGHS 是纯 pip 依赖（无需外部二进制），CBC 作为兜底
SOLVER_CHAIN = ("HiGHS", "PULP_CBC_CMD")


@dataclass
class SolveResult:
    """一次求解的完整产物 —— 校验层的输入。"""

    status: str                      # Optimal | Infeasible | Unbounded | NotSolved | Error
    objective_value: float | None
    solution: dict[str, float] = field(default_factory=dict)
    duals: dict[str, float] = field(default_factory=dict)        # 约束影子价格（仅 LP）
    reduced_costs: dict[str, float] = field(default_factory=dict)  # 变量检验数（仅 LP）
    solver_name: str = ""
    elapsed_sec: float = 0.0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "Optimal"


def build(spec: ProblemSpec) -> pulp.LpProblem:
    """ProblemSpec -> PuLP 问题对象。"""
    sense = pulp.LpMaximize if spec.sense == "maximize" else pulp.LpMinimize
    prob = pulp.LpProblem(spec.name, sense)

    variables: dict[str, pulp.LpVariable] = {}
    for vs in spec.variables:
        if vs.type == "binary":
            # PuLP 的 binary 不接受显式界（内部固定 0/1），传了会被忽略造成隐蔽分歧
            variables[vs.name] = pulp.LpVariable(vs.name, cat="Binary")
        else:
            cat = "Continuous" if vs.type == "continuous" else "Integer"
            variables[vs.name] = pulp.LpVariable(vs.name, lowBound=vs.lower, upBound=vs.upper, cat=cat)

    prob += pulp.lpSum(coef * variables[nm] for nm, coef in spec.objective.items())

    for cs in spec.constraints:
        expr = pulp.lpSum(coef * variables[nm] for nm, coef in cs.coefficients.items())
        if cs.sense == "<=":
            prob += (expr <= cs.rhs, cs.name)
        elif cs.sense == ">=":
            prob += (expr >= cs.rhs, cs.name)
        else:
            prob += (expr == cs.rhs, cs.name)
    return prob


def solve(spec: ProblemSpec, time_limit_sec: float | None = None) -> SolveResult:
    """按求解器链依次尝试；返回带对偶信息的结果。"""
    t0 = time.perf_counter()
    last_err = ""
    want_duals = not spec.is_integer          # 整数模型没有有意义的影子价格，不取
    for name in SOLVER_CHAIN:
        try:
            prob = build(spec)
            prob.solve(_make_solver(name, time_limit_sec))
            status = pulp.LpStatus[prob.status]
            elapsed = time.perf_counter() - t0
            if status != "Optimal":
                # 不可行/无界是"模型自身的属性"，不是求解器故障 —— 原样上报给校验/修复层
                return SolveResult(status=status, objective_value=None, solver_name=name, elapsed_sec=elapsed)
            solution = {v.name: float(v.value() or 0.0) for v in prob.variables()}
            obj = pulp.value(prob.objective)
            duals: dict[str, float] = {}
            reduced: dict[str, float] = {}
            if want_duals:
                duals = {c.name: float(c.pi) for c in prob.constraints.values() if c.pi is not None}
                reduced = {v.name: float(v.dj) for v in prob.variables() if v.dj is not None}
            return SolveResult(
                status=status,
                objective_value=float(obj) if obj is not None else None,
                solution=solution,
                duals=duals,
                reduced_costs=reduced,
                solver_name=name,
                elapsed_sec=elapsed,
            )
        except Exception as exc:  # noqa: BLE001 - 求解器链要吞掉单家异常继续试下一家
            last_err = f"{type(exc).__name__}: {exc}"
            continue
    return SolveResult(status="Error", objective_value=None, error=last_err,
                       elapsed_sec=time.perf_counter() - t0)


def _make_solver(name: str, time_limit_sec: float | None) -> Any:
    if name == "HiGHS":
        kw: dict[str, Any] = {"msg": 0}
        if time_limit_sec:
            kw["time_limit"] = time_limit_sec
        return pulp.HiGHS(**kw)
    kw = {"msg": 0}
    if time_limit_sec:
        kw["timeLimit"] = int(time_limit_sec)
    return pulp.PULP_CBC_CMD(**kw)
