"""评测集构造：100 题，每题带**参考模型**（ground truth）。

## 为什么必须有参考模型

四个指标里最硬的是"校验拦截率"。而校验层原理上拦不住"模型自洽但题意错"
（实测见 grounding.py 顶注），所以拦截率只能这样测：
    拿参考模型 -> 人为注入某类错 -> 看校验层是否报警
这就是"错误注入 harness"。没有参考模型，拦截率就只能靠嘴说 —— 那正是套壳 Demo 的做法。

## 题目的真值从哪来（诚实交代）

每题由**同一组参数**同时生成"中文题干"与"参考模型"，因此参考模型的正确性是构造性的；
参数随机（固定种子，可复现），生成后立刻用求解器自证：不可行/无界的题当场丢弃重采样。
另外每题的参考最优值都会被求解器复算一次写进 JSON，便于外部核对。

##  families 的设计意图

| family | 题量 | rule 后端 | 说明 |
|---|---|---|---|
| prod2 | 20 | ✓ | 双产品资源分配（整数），主力题型 |
| prod2c | 10 | ✓ | 同上但连续（吨/千克），守可分性判断 |
| prod3 | 15 | ✓ | 三产品三资源，测规模扩展 |
| diet | 15 | ✓ | 配料问题，最小化 + 成分矩阵 |
| demand | 10 | ✓ | 资源上限 + 需求下限混合（<= 与 >= 共存） |
| knapsack | 10 | ✗ | 0-1 选择，需要 binary 变量族 |
| transport | 8 | ✗ | 运输问题，变量数=产×销 |
| colloq | 12 | ✗ | 口语化题干，句式超出文法 |

后三个族**故意**留成 rule 打不动的形态：它们是 llm 后端的价值区间，也是本项目
"能力边界画在哪儿"的实证。指标按族分开呈现，绝不合并成一个好看的平均数。
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from opt_agent.builder import solve
from opt_agent.schema import ProblemSpec

#: 主力活动的中文命名
ACT2 = ["甲", "乙"]
ACT3 = ["甲", "乙", "丙"]
RES_NAMES = ["原料", "设备工时", "人工工时", "电力", "仓容", "资金"]
NUT_NAMES = ["蛋白质", "维生素", "钙质", "纤维", "脂肪"]
FOOD_NAMES = ["甲", "乙", "丙"]


@dataclass
class Item:
    id: str
    family: str
    text: str
    ref: dict            # 参考模型（ProblemSpec.to_dict）
    ref_optimum: float   # 参考最优值（求解器复算，非手填）
    rule_parseable: bool # 设计意图：rule 后端应否吃得下
    note: str = ""


def _spec(name: str, sense: str, variables: list[dict], objective: dict,
          constraints: list[dict]) -> dict:
    """构造参考模型并自证可解。不可行/无界直接抛错，让生成器重采样。"""
    spec = ProblemSpec.from_dict({"name": name, "sense": sense, "variables": variables,
                                  "objective": objective, "constraints": constraints})
    res = solve(spec)
    if not res.ok:
        raise ValueError(f"参考模型不可解: {res.status} {res.error}")
    return spec.to_dict()


def _distinct(nums: list[int]) -> list[int]:
    """资源上限必须互不相同 —— 解析器按 rhs 数值去重，重复值会被当成同一条约束。"""
    return len(set(nums)) == len(nums)


# ============================================================ 各题型生成器
def gen_prod(rng: random.Random, *, n_acts: int, integer: bool, idx: int, family: str) -> Item | None:
    """资源分配主力族：max cᵀx s.t. Ax<=b, x>=0（可选整数）。"""
    acts = ACT2 if n_acts == 2 else ACT3
    unit = "件" if integer else "吨"
    obj = {a: rng.randint(3, 12) for a in acts}
    n_res = 2 if n_acts == 2 else 3
    rhs = [rng.randint(20, 90) for _ in range(n_res)]
    if not _distinct(rhs):
        return None
    cons, coeffs_rows = [], []
    for i, r in enumerate(rhs):
        row = {a: rng.randint(1, 8) for a in acts}
        if row in coeffs_rows:      # 重复约束行会让参考模型冗余，也可能让解析歧义
            return None
        coeffs_rows.append(row)
        cons.append({"name": f"res_{i+1}", "coefficients": row, "sense": "<=", "rhs": float(r),
                     "description": f"{RES_NAMES[i]}上限"})
    text = (f"某工厂计划生产{'、'.join(acts)}{'两' if n_acts==2 else '三'}种产品。"
            + "，".join(f"每{unit}{a}利润{obj[a]}元" for a in acts) + "。"
            + "；".join(f"{RES_NAMES[i]}共有{rhs[i]}{['单位','小时','度'][i % 3]}，"
                        + "、".join(f"每{unit}{a}消耗{cons[i]['coefficients'][a]}" for a in acts)
                        for i in range(n_res))
            + "。问各产品各生产多少，可使总利润最大？")
    variables = [{"name": a, "type": "integer" if integer else "continuous", "lower": 0} for a in acts]
    try:
        ref = _spec(f"{family}_{idx}", "maximize", variables, {a: float(obj[a]) for a in acts}, cons)
    except ValueError:
        return None
    return Item(id=f"{family}-{idx:03d}", family=family, text=text, ref=ref,
                ref_optimum=solve(ProblemSpec.from_dict(ref)).objective_value, rule_parseable=True)


def gen_diet(rng: random.Random, idx: int) -> Item | None:
    """配料族：min cᵀx s.t. Nx>=d（成分矩阵，连续）。"""
    foods = ACT2 if rng.random() < 0.6 else ACT3
    nuts = rng.sample(NUT_NAMES, 2)
    cost = {f: round(rng.uniform(1.5, 6.0), 1) for f in foods}
    content = {f: {n: rng.randint(1, 12) for n in nuts} for f in foods}
    need = {n: rng.randint(10, 60) for n in nuts}
    cons = [{"name": f"nut_{i+1}", "coefficients": {f: float(content[f][n]) for f in foods},
             "sense": ">=", "rhs": float(need[n]), "description": f"{n}至少{need[n]}"}
            for i, n in enumerate(nuts)]
    text = (f"某食堂要配一份营养餐，需要{('、'.join(foods))}{'两' if len(foods)==2 else '三'}种食材。"
            + "，".join(f"每千克{f}成本{cost[f]}元" for f in foods) + "。"
            + "，".join(f"每千克{f}含" + "、".join(f"{n}{content[f][n]}克" for n in nuts) for f in foods)
            + f"。一份餐至少需要" + "、".join(f"{n}{need[n]}克" for n in nuts)
            + "。要求成本最小。")
    variables = [{"name": f, "type": "continuous", "lower": 0} for f in foods]
    try:
        ref = _spec(f"diet_{idx}", "minimize", variables, {f: float(cost[f]) for f in foods}, cons)
    except ValueError:
        return None
    return Item(id=f"diet-{idx:03d}", family="diet", text=text, ref=ref,
                ref_optimum=solve(ProblemSpec.from_dict(ref)).objective_value, rule_parseable=True)


def gen_demand(rng: random.Random, idx: int) -> Item | None:
    """混合族：资源上限 + 各活动最低需求（<= 与 >= 共存，最贴近真实排产）。"""
    acts = ACT2
    obj = {a: rng.randint(4, 15) for a in acts}
    rhs = [rng.randint(30, 100), rng.randint(20, 80)]
    if not _distinct(rhs):
        return None
    mins = {a: rng.randint(2, 8) for a in acts}
    rows = [{a: rng.randint(1, 6) for a in acts} for _ in range(2)]
    cons = [{"name": "res_1", "coefficients": {a: float(rows[0][a]) for a in acts}, "sense": "<=",
             "rhs": float(rhs[0]), "description": "原料上限"},
            {"name": "res_2", "coefficients": {a: float(rows[1][a]) for a in acts}, "sense": "<=",
             "rhs": float(rhs[1]), "description": "工时上限"}]
    dem = [{"name": f"dem_{a}", "coefficients": {a: 1.0}, "sense": ">=", "rhs": float(mins[a]),
             "description": f"{a}最低需求"} for a in acts]
    text = (f"某车间生产{('、'.join(acts))}两种产品，每{'件'}{acts[0]}利润{obj[acts[0]]}元，"
            f"每件{acts[1]}利润{obj[acts[1]]}元。原料共有{rhs[0]}公斤，每件{acts[0]}消耗{rows[0][acts[0]]}"
            f"、每件{acts[1]}消耗{rows[0][acts[1]]}；设备工时共有{rhs[1]}小时，每件{acts[0]}消耗{rows[1][acts[0]]}"
            f"、每件{acts[1]}消耗{rows[1][acts[1]]}。按订单，{acts[0]}的产量至少{mins[acts[0]]}件，"
            f"{acts[1]}的销量至少{mins[acts[1]]}件。求最大利润。")
    variables = [{"name": a, "type": "integer", "lower": 0} for a in acts]
    try:
        ref = _spec(f"demand_{idx}", "maximize", variables, {a: float(obj[a]) for a in acts}, cons + dem)
    except ValueError:
        return None
    return Item(id=f"demand-{idx:03d}", family="demand", text=text, ref=ref,
                ref_optimum=solve(ProblemSpec.from_dict(ref)).objective_value, rule_parseable=True)


def gen_knapsack(rng: random.Random, idx: int) -> Item | None:
    """0-1 选择族（rule 后端应失败）：需要 binary 变量，文法里没有这一支。"""
    k = rng.randint(4, 6)
    names = [f"物品{i+1}" for i in range(k)]
    val = {n: rng.randint(10, 60) for n in names}
    wt = {n: rng.randint(3, 20) for n in names}
    cap = rng.randint(25, 50)
    cons = [{"name": "cap", "coefficients": {n: float(wt[n]) for n in names}, "sense": "<=",
             "rhs": float(cap), "description": "载重上限"}]
    text = (f"一辆货车最多能装 {cap} 公斤。现有 {k} 件货物要挑若干件装走，不能拆件："
            + "，".join(f"{n}重{wt[n]}公斤、价值{val[n]}元" for n in names)
            + "。问装哪些货物总价值最大？")
    variables = [{"name": n, "type": "binary"} for n in names]
    try:
        ref = _spec(f"kp_{idx}", "maximize", variables, {n: float(val[n]) for n in names}, cons)
    except ValueError:
        return None
    return Item(id=f"kp-{idx:03d}", family="knapsack", text=text, ref=ref,
                ref_optimum=solve(ProblemSpec.from_dict(ref)).objective_value, rule_parseable=False,
                note="binary 变量族，超出 rule 文法")


def gen_transport(rng: random.Random, idx: int) -> Item | None:
    """运输族（rule 后端应失败）：变量数 = 产 × 销，且等式约束成对出现。"""
    sup = ["A", "B"]
    dem = ["C", "D"] if rng.random() < 0.5 else ["C", "D", "E"]
    supply = {s: rng.randint(20, 60) for s in sup}
    demand = {d: rng.randint(10, 40) for d in dem}
    if sum(supply.values()) != sum(demand.values()):
        # 保持产销平衡，否则参考模型不可行，得凭空丢弃一堆题
        demand[dem[-1]] = sum(supply.values()) - sum(demand[d] for d in dem[:-1])
        if demand[dem[-1]] <= 0:
            return None
    cost = {(s, d): rng.randint(1, 9) for s in sup for d in dem}
    var_names = [f"{s}{d}" for s in sup for d in dem]
    cons = ([{"name": f"sup_{s}", "coefficients": {f"{s}{d}": 1.0 for d in dem}, "sense": "==",
              "rhs": float(supply[s]), "description": f"{s} 产地供给"} for s in sup]
            + [{"name": f"dem_{d}", "coefficients": {f"{s}{d}": 1.0 for s in sup}, "sense": "==",
                "rhs": float(demand[d]), "description": f"{d} 销地需求"} for d in dem])
    # 两个分支都**不带**句号收尾：下一行统一补 "。"，否则题干出现"调货。。"
    text = (f"公司有 {('、'.join(sup))} 两个仓库，要往 {('、'.join(dem))} 三个销售点调货"
            if len(dem) == 3 else
            f"公司有 {('、'.join(sup))} 两个仓库，要往 {('、'.join(dem))} 两个销售点调货")
    text += "。" + "。".join(f"{s}仓可发出{supply[s]}吨" for s in sup) + "。"
    text += "。".join(f"{d}点需要{demand[d]}吨" for d in dem) + "。"
    text += "单位运费：" + "，".join(f"从{s}到{d}每{cost[(s,d)]}元" for s in sup for d in dem) + "。求总运费最小。"
    variables = [{"name": v, "type": "continuous", "lower": 0} for v in var_names]
    try:
        ref = _spec(f"tp_{idx}", "minimize", variables, {f"{s}{d}": float(cost[(s, d)]) for s in sup for d in dem}, cons)
    except ValueError:
        return None
    return Item(id=f"tp-{idx:03d}", family="transport", text=text, ref=ref,
                ref_optimum=solve(ProblemSpec.from_dict(ref)).objective_value, rule_parseable=False,
                note="产×销变量 + 等式约束，超出 rule 文法")


def gen_colloq(rng: random.Random, idx: int) -> Item | None:
    """口语化族（rule 后端应失败）：变量名是复合词，句式不带'每X''共有'触发词。"""
    prods = [("奶油蛋糕", "巧克力蛋糕"), ("外卖套餐A", "外卖套餐B"), ("手工面包", "抹茶饼干")][idx % 3]
    p1, p2 = prods
    v1, v2 = rng.randint(8, 20), rng.randint(6, 18)
    f1, f2 = rng.randint(2, 6), rng.randint(1, 5)
    flour = rng.randint(40, 120)
    hours = rng.randint(10, 40)
    h1, h2 = rng.randint(1, 4), rng.randint(1, 3)
    text = (f"小张开了一家甜品店，主要卖{p1}和{p2}。{p1}卖出一个能赚{v1}块，{p2}是{v2}块。"
            f"店里面粉一共就{flour}斤，{p1}一个要用{f1}斤，{p2}一个用{f2}斤。"
            f"人工也只有{hours}个钟头，{p1}一个耗{h1}个钟头，{p2}一个耗{h2}个钟头。"
            f"帮小张算下今天各做多少个最划算。")
    acts = ["x1", "x2"]
    cons = [{"name": "flour", "coefficients": {"x1": float(f1), "x2": float(f2)}, "sense": "<=",
             "rhs": float(flour), "description": "面粉"},
            {"name": "labor", "coefficients": {"x1": float(h1), "x2": float(h2)}, "sense": "<=",
             "rhs": float(hours), "description": "人工"}]
    variables = [{"name": a, "type": "integer", "lower": 0} for a in acts]
    obj = {"x1": float(v1), "x2": float(v2)}
    try:
        ref = _spec(f"cq_{idx}", "maximize", variables, obj, cons)
    except ValueError:
        return None
    return Item(id=f"cq-{idx:03d}", family="colloq", text=text, ref=ref,
                ref_optimum=solve(ProblemSpec.from_dict(ref)).objective_value, rule_parseable=False,
                note="口语题干：复合变量名 + 无'每件/共有'触发词")


# ============================================================ 汇总
PLAN = [
    ("prod2", 20, lambda r, i: gen_prod(r, n_acts=2, integer=True, idx=i, family="prod2")),
    ("prod2c", 10, lambda r, i: gen_prod(r, n_acts=2, integer=False, idx=i, family="prod2c")),
    ("prod3", 15, lambda r, i: gen_prod(r, n_acts=3, integer=True, idx=i, family="prod3")),
    ("diet", 15, lambda r, i: gen_diet(r, i)),
    ("demand", 10, lambda r, i: gen_demand(r, i)),
    ("knapsack", 10, lambda r, i: gen_knapsack(r, i)),
    ("transport", 8, lambda r, i: gen_transport(r, i)),
    ("colloq", 12, lambda r, i: gen_colloq(r, i)),
]


def build_dataset(total_target: int = 100, seed: int = 20261011) -> list[Item]:
    """按 PLAN 生成数据集。随机重采样直到每题自证可解，故题量可能少于目标 —— 差数如实报告。"""
    rng = random.Random(seed)
    items: list[Item] = []
    for family, want, gen in PLAN:
        made, guard = 0, 0
        while made < want and guard < want * 60:
            guard += 1
            it = gen(rng, made + 1)
            if it is None:
                continue
            made += 1
            items.append(it)
        if made < want:
            print(f"[warn] {family} 仅生成 {made}/{want}（重采样上限内始终不可行，如实少题）")
    return items[:total_target]


def family_stats(items: list[Item]) -> dict:
    out: dict[str, dict] = {}
    for it in items:
        d = out.setdefault(it.family, {"n": 0, "rule_parseable": 0})
        d["n"] += 1
        d["rule_parseable"] += int(it.rule_parseable)
    return out


if __name__ == "__main__":
    ds = build_dataset()
    print(f"总题数 = {len(ds)}")
    for fam, st in family_stats(ds).items():
        print(f"  {fam:10s} n={st['n']:3d} rule可解析={st['rule_parseable']}")
    print("\n样例题干（prod2-001）:\n", ds[0].text[:180], "...")
    print("\n参考最优值分布:", sorted(round(i.ref_optimum, 2) for i in ds)[:8], "...")
