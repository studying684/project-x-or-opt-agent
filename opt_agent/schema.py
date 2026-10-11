"""结构化建模契约 (ProblemSpec)。

本项目所有解析后端（规则解析 / LLM 解析）都必须产出这一个数据结构，
下游的建模层、校验层、求解层只认这个结构 —— 这是"LLM 输出可被机器验错"的前提。

设计要点（面试高频追问）：
  * 为什么不用字符串直接生成 PuLP 代码？
      答：代码串无法静态校验，也无法定位"错在哪个约束"。把 LLM 输出约束到一个
      有限、可枚举、可逐字段验证的数据结构上，才可能做第④段解校验层。
  * 为什么系数用 (var_name -> coefficient) 的稀疏字典而不是稠密向量？
      答：LP/MIP 的约束矩阵天然稀疏；字典形式对变量增删鲁棒，也便于校验
      "引用了不存在的变量"这类 LLM 典型幻觉。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

# ---------------------------------------------------------------- 枚举常量
VAR_TYPES = ("continuous", "integer", "binary")
SENSES = ("<=", ">=", "==")
OBJ_SENSES = ("maximize", "minimize")

#: 浮点比较容差（校验层全局统一口径，可被环境变量覆盖 —— 见 config.py）
DEFAULT_TOL = 1e-6


def _as_float(value: Any, where: str) -> float:
    """把外部输入（LLM JSON）强制转成 float，失败即报错而非静默默认。"""
    if isinstance(value, bool):  # bool 是 int 子类，必须先拦住，否则 True->1.0 是隐蔽 bug
        raise ValueError(f"{where}: 布尔值不是合法系数")
    if isinstance(value, (int, float)):
        f = float(value)
    elif isinstance(value, str):
        try:
            f = float(value.strip())
        except ValueError as exc:  # 非数字字符串 = LLM 幻觉典型形态
            raise ValueError(f"{where}: 无法解析为数字 {value!r}") from exc
    else:
        raise ValueError(f"{where}: 类型不支持 {type(value).__name__}")
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"{where}: 不允许 NaN/Inf")
    return f


# ---------------------------------------------------------------- 数据结构
@dataclass
class VarSpec:
    """一个决策变量。"""

    name: str
    type: str = "continuous"
    lower: float | None = None
    upper: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("变量名不能为空")
        if self.type not in VAR_TYPES:
            raise ValueError(f"变量 {self.name}: type 必须是 {VAR_TYPES}，收到 {self.type!r}")
        if self.lower is not None:
            self.lower = _as_float(self.lower, f"变量 {self.name}.lower")
        if self.upper is not None:
            self.upper = _as_float(self.upper, f"变量 {self.name}.upper")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(f"变量 {self.name}: 下界 {self.lower} > 上界 {self.upper}")
        if self.type == "binary":
            # 0-1 变量的界必须是 [0,1]，否则是建模口径矛盾（LLM 常写 [0,10] 却标 binary）
            lo = 0.0 if self.lower is None else self.lower
            hi = 1.0 if self.upper is None else self.upper
            if not (math.isclose(lo, 0.0, abs_tol=DEFAULT_TOL) and math.isclose(hi, 1.0, abs_tol=DEFAULT_TOL)):
                raise ValueError(f"binary 变量 {self.name}: 界必须是 [0,1]，收到 [{lo},{hi}]")
            self.lower, self.upper = 0.0, 1.0


@dataclass
class ConstraintSpec:
    """一个线性约束： sum(c_i * x_i) <sense> rhs"""

    name: str
    coefficients: dict[str, float] = field(default_factory=dict)
    sense: str = "<="
    rhs: float = 0.0
    description: str = ""

    def __post_init__(self) -> None:
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("约束名不能为空")
        if self.sense not in SENSES:
            raise ValueError(f"约束 {self.name}: sense 必须是 {SENSES}，收到 {self.sense!r}")
        self.rhs = _as_float(self.rhs, f"约束 {self.name}.rhs")
        clean: dict[str, float] = {}
        for k, v in self.coefficients.items():
            clean[str(k).strip()] = _as_float(v, f"约束 {self.name} 系数[{k}]")
        self.coefficients = clean


@dataclass
class ProblemSpec:
    """完整的数学规划模型 —— 本项目的唯一建模真源。"""

    name: str
    sense: str = "maximize"
    variables: list[VarSpec] = field(default_factory=list)
    objective: dict[str, float] = field(default_factory=dict)
    constraints: list[ConstraintSpec] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.sense not in OBJ_SENSES:
            raise ValueError(f"sense 必须是 {OBJ_SENSES}，收到 {self.sense!r}")
        self.var_names: set[str] = set()
        for v in self.variables:
            if v.name in self.var_names:
                raise ValueError(f"重复变量名 {v.name}")
            self.var_names.add(v.name)
        self.objective = {str(k).strip(): _as_float(val, f"目标系数[{k}]") for k, val in self.objective.items()}
        self.constraints = list(self.constraints)
        # 引用完整性：目标/约束里不许出现未声明变量（LLM 最常见幻觉之一）
        for where, coeffs in [("目标函数", self.objective)] + [(c.name, c.coefficients) for c in self.constraints]:
            unknown = [k for k in coeffs if k not in self.var_names]
            if unknown:
                raise ValueError(f"{where} 引用了未声明变量 {unknown}")
        # 约束名唯一
        cnames = [c.name for c in self.constraints]
        if len(cnames) != len(set(cnames)):
            dup = sorted({n for n in cnames if cnames.count(n) > 1})
            raise ValueError(f"重复约束名 {dup}")

    # ------------------------------------------------------------ 序列化
    def variable(self, name: str) -> VarSpec | None:
        for v in self.variables:
            if v.name == name:
                return v
        return None

    def to_dict(self) -> dict[str, Any]:
        # objective / coefficients 必须**拷出去**：原样返回活引用，会让调用方
        # 以为拿到的是快照、实际改的是模型本体（评测 harness 就因此把参考模型改脏，
        # 25 条注入被误记为 schema 拦截，拦截率虚高 —— 见 4e87af1）。
        return {
            "name": self.name,
            "sense": self.sense,
            "variables": [
                {"name": v.name, "type": v.type, "lower": v.lower, "upper": v.upper, "description": v.description}
                for v in self.variables
            ],
            "objective": dict(self.objective),
            "constraints": [
                {"name": c.name, "coefficients": dict(c.coefficients), "sense": c.sense, "rhs": c.rhs,
                 "description": c.description}
                for c in self.constraints
            ],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProblemSpec":
        """从外部 JSON（LLM 输出/评测集）构造；结构错误一律抛 ValueError 并带字段定位。"""
        if not isinstance(data, dict):
            raise ValueError(f"模型 JSON 顶层必须是对象，收到 {type(data).__name__}")
        missing = [k for k in ("name", "variables", "objective", "constraints") if k not in data]
        if missing:
            raise ValueError(f"模型缺少必需字段 {missing}")
        variables = [VarSpec(**{k: v for k, v in var.items() if k in {"name", "type", "lower", "upper", "description"}})
                     for var in data["variables"]]
        constraints = [
            ConstraintSpec(**{k: c.get(k) for k in ("name", "coefficients", "sense", "rhs", "description")
                              if c.get(k) is not None})
            for c in data["constraints"]
        ]
        return cls(
            name=data["name"],
            sense=data.get("sense", "maximize"),
            variables=variables,
            objective=dict(data["objective"] or {}),
            constraints=constraints,
            notes=data.get("notes", ""),
        )

    # ------------------------------------------------------------ 便捷查询
    def var(self, name: str) -> VarSpec:
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(name)

    @property
    def is_integer(self) -> bool:
        return any(v.type in ("integer", "binary") for v in self.variables)


def objective_value(spec: "ProblemSpec", solution: dict[str, float]) -> float:
    """按给定赋值算目标值 —— 全项目唯一口径（校验层与指标层都调它，不许各写一份）。"""
    return sum(c * solution.get(name, 0.0) for name, c in spec.objective.items())


def spec_from_dict(data: dict[str, Any]) -> ProblemSpec:
    """函数式别名，便于在解析管线里当 mapper 用。"""
    return ProblemSpec.from_dict(data)
