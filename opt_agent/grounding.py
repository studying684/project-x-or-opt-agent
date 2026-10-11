"""⑤题意忠实性校验层（grounding）—— 抓"模型自洽但偏离题意"的错。

## 为什么需要这一层（本项目最核心的一个设计决策）

实测发现：一致性校验（validator.py）**抓不到**这四类错 ——
    约束方向写反 / 目标系数抄错 / 整数变量退化成连续 / 整条约束丢失
原因很简单：这些错误产出的模型**自身完全自洽**，求解器照样返回 Optimal。
"模型内部没矛盾"与"模型忠实于题意"是两件正交的事，前者原理上推不出后者。

## 本层的做法：把模型反向钉回原文

不靠 LLM 判断 LLM（那只是把幻觉换了个地方），而是用**确定性规则**做四组守恒检查：

| 检查 | 原理 | 抓到的错 |
|---|---|---|
| 数字守恒（幻觉数） | 模型里出现的每个数，必须能在原文里找到出处 | 系数抄错 5→50 |
| 数字守恒（漏项） | 原文里的每个资源数字，必须被模型某处消费 | 整条约束丢失（24 消失） |
| 方向对齐 | 按 rhs 数字定位原文句子，比对"不超过/至少"与约束 sense | 约束方向写反 |
| 离散性守恒 | 原文出现"件/台/箱/人/辆"等离散量词 → 变量不该是 continuous | 整数退化 |

这套检查的强度来自一个朴素事实：**LLM 抄错数字时，那个错数字在原文里不存在**。

## 诚实的边界（面试会被追问，先写在这儿）

- 原文数字被"合法改写"会误报（如原文"半小时"、模型写 0.5）。故漏项检查按**相对容差**匹配，
  且只对"未被任何模型数字解释"的原文数字告警，不阻断。
- 方向对齐依赖"rhs 数字在原文中可定位"；同一数字多处出现时取最紧的一句，是启发式。
- 本层不是完备的题意校验，它把"不可判"的问题**收敛成了一批可判的高频形态**。
  覆盖率靠评测集实测，不靠声称。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import ProblemSpec
from .validator import SEV_BLOCKING, SEV_WARNING, Issue, ValidationReport

# 离散量词：出现这些量词的计数变量，不该是 continuous
DISCOURSE_TOKENS = "件台箱人辆个套批次顿趟班次台份"

#: 度量单位（连续量纲）：**必须**紧跟在「每」后面才算数 —— "每吨甲消耗1" 说明决策变量按吨计、
#: 可以取小数；而"设备工时共有85小时"里的"小时"是资源侧量纲，跟变量的整数性无关。
#: 这个限定不是为了周全，是为了不误伤：不加「每」前缀时 diet 族正确模型会被成片误报。
MEASURE_UNIT_RE = re.compile(r"每\s*(吨|千克|公斤|斤|升|毫升|米|公里|厘米|平方米|亩|千瓦|度)")
# 方向关键词 -> 期望的约束 sense
# 注：<= 这一组刻意收得宽 —— 中文题意里"资源上限"最常写成"共/现有/总计"这类存量词，
#     而不是直白的"不超过"。实测第一版就是漏了"共"导致"方向写反"漏检（见 git 历史）。
DIRECTION_HINTS = [
    ("<=", ("不超过", "不超", "至多", "最多", "不能超过", "不得超", "限制为", "可用", "上限", "以内",
            "共", "共有", "总计", "总量", "现有", "拥有", "计划", "库存", "可供", "仅有")),
    (">=", ("至少", "不少于", "不低于", "必须满足", "至少需要", "最少", "下限", "不得少于", "要保证",
            "需要", "必须", "要求", "供应", "配比至少")),
    ("==", ("恰好", "正好", "等于", "刚好")),
]

_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)(?:\s*[.,，]\s*(\d+))?")
# 断句把「，、」也算进去：中文题目里"每件A耗6单位"和"工时共6小时"若不断开，
# 同一数字会定位到错误的从句，方向对齐就废了。
_SENT_SPLIT = re.compile(r"[。；;！!,，、\n]")


@dataclass
class GroundingReport:
    """忠实性校验产出。"""

    issues: list[Issue] = field(default_factory=list)
    matched: dict = field(default_factory=dict)   # 命中率统计用（评测集要算指标）

    @property
    def passed(self) -> bool:
        return not [i for i in self.issues if i.severity == SEV_BLOCKING]

    @property
    def blocking_codes(self) -> list[str]:
        """与 ValidationReport 同口径：调用方不该自己记 severity 常量。"""
        return [i.code for i in self.issues if i.severity == SEV_BLOCKING]

    @property
    def warning_codes(self) -> list[str]:
        return [i.code for i in self.issues if i.severity == SEV_WARNING]


def extract_numbers(text: str) -> list[float]:
    """从中文原文抽数字。支持 '1,234' 千分位与小数。"""
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        whole = m.group(0).replace(" ", "")
        # 千分位组合：'1,234' -> 1234
        if m.group(1) and m.group(2) and len(m.group(1)) == 1 and len(m.group(2)) == 3:
            out.append(float(m.group(1) + m.group(2)))
            continue
        try:
            out.append(float(whole.replace(",", "")))
        except ValueError:
            continue
    return out


def _model_numbers(spec: ProblemSpec) -> list[float]:
    """模型侧全部数字：目标系数、约束系数、rhs、变量界。"""
    nums = list(spec.objective.values())
    for cs in spec.constraints:
        nums.extend(cs.coefficients.values())
        nums.append(cs.rhs)
    for v in spec.variables:
        if v.lower is not None:
            nums.append(v.lower)
        if v.upper is not None:
            nums.append(v.upper)
    return [n for n in nums if n != 0.0]


def _explained(num: float, pool: list[float], rel_tol: float = 1e-6) -> bool:
    """num 是否被模型侧某个数解释（相等，或是某数的整数倍/约数关系不算 —— 只认同值）。"""
    return any(abs(num - p) <= rel_tol * max(1.0, abs(p)) for p in pool)


def _locate(text: str, target: float) -> str | None:
    """找出最能代表 target 这个数字语义的那个从句。

    同一数字可能在多个从句出现（例：'工时共6小时' 与 '每件A耗6单位' 都含 6）。
    策略：**优先返回带方向关键词的那句** —— 因为方向对齐只关心"这个数字是被当上限还是下调用"。
    没有带方向词的句子时，退回第一个含该数字的句子。
    """
    candidates = [s for s in _SENT_SPLIT.split(text) if any(abs(n - target) <= 1e-9 for n in extract_numbers(s))]
    if not candidates:
        return None
    for s in candidates:
        if any(h in s for _, hints in DIRECTION_HINTS for h in hints):
            return s
    return candidates[0]


def _fragments_with(text: str, target: float) -> list[str]:
    """返回**所有**含该数字的从句。必须全取而不是取第一个：
    同一数值常挂在不同活动身上（甲耗3、丙也耗3），只看第一句会把正确模型判成张冠李戴。"""
    return [s for s in _SENT_SPLIT.split(text)
            if any(abs(n - target) <= 1e-9 for n in extract_numbers(s))]


def _num_owners(text: str, var_names: list[str]) -> dict[float, set[str]]:
    """数字 -> 在原文里**可能**拥有它活动的集合。

    关键是承前省：中文题干常写"每千克甲含蛋白质5克、维生素2克"，用 、 切开后
    第二从句只剩"维生素2克"，字面上没有主语。早期版本按字面同句判定，
    把这种省略主语的正确建模判成"张冠李戴"，100 题正确模型误报 9%（diet/knapsack 族）。
    这里按出现顺序扫描，无主语的从句继承上一个有主语从句的主语。
    """
    owners: dict[float, set[str]] = {}
    cur: str | None = None
    for frag in _SENT_SPLIT.split(text):
        named = [v for v in var_names if v in frag]
        subject = named[0] if named else cur
        if named:
            cur = named[0]
        if subject is None:
            continue
        for n in extract_numbers(frag):
            owners.setdefault(n, set()).add(subject)
    return owners


def check_grounding(spec: ProblemSpec, text: str) -> GroundingReport:
    """把模型钉回原文做五组守恒检查。"""
    rep = GroundingReport()
    mnums = _model_numbers(spec)
    onums = extract_numbers(text)

    # ---- 1. 幻觉数：模型里有、原文里没有的数（只查系数与 rhs，界允许推导）
    # 1.0 豁免：把"甲产量至少4件"写成 1·甲>=4 时，系数 1 是**建模补出来的单位系数**，
    # 原文里当然找不到。早期没豁免，100 题正确模型误报 13%（全是 demand 族的 >=1.0 系数）。
    coeff_rhs = [n for n in spec.objective.values() if abs(n - 1.0) > 1e-9]
    for cs in spec.constraints:
        coeff_rhs.extend(n for n in cs.coefficients.values() if abs(n - 1.0) > 1e-9)
        coeff_rhs.append(cs.rhs)
    phantoms = [n for n in coeff_rhs if n != 0.0 and not _explained(n, onums)]
    if phantoms:
        rep.issues.append(Issue(
            "GROUNDING_PHANTOM_NUMBER", SEV_BLOCKING,
            f"模型出现原文没有的数字 {sorted(set(phantoms))}（疑似系数抄错）",
            {"phantom": sorted(set(phantoms)), "text_numbers": onums}))

    # ---- 2. 漏项：原文里的资源数字，模型没消费
    dropped = [n for n in onums if n != 0.0 and not _explained(n, mnums)]
    if dropped:
        rep.issues.append(Issue(
            "GROUNDING_DROPPED_NUMBER", SEV_WARNING,
            f"原文数字 {sorted(set(dropped))} 未在模型中出现（可能漏建约束/系数）",
            {"dropped": sorted(set(dropped))}))

    # ---- 3. 方向对齐：按 rhs 定位原文句，比对 sense
    # 分级原则（这一条是被误报"教"出来的）：
    #   <= <-> >=  互相反转 => 可行域天差地别，必然是错 —— blocking
    #   >= <-> ==  => "恰好满足/产销平衡"是合法建模选择，只是收紧 —— warning
    # 早期没做分级，100 题正确模型误报 8%，全部来自运输题的"D点需要40吨"被硬映射成 >=。
    checked = 0
    for cs in spec.constraints:
        sent = _locate(text, cs.rhs)
        if not sent:
            continue
        checked += 1
        for expect, hints in DIRECTION_HINTS:
            hit = next((h for h in hints if h in sent), None)
            if not hit or cs.sense == expect:
                continue
            # 方向反转判定：只认 "<=" 与 ">=" 这一对互相反转 = 必然错。
            # 上一版写成 {(a,b),(b,a)} 再拿 frozenset(...) in 去查，恒为 False，
            # 于是"必然错的方向反转"被整体降级成告警，硬拦率与误报率两个数字同时失真。
            # ">=" 与 "==" 之间是合法收紧（产销平衡运输题就是把"需要N"建成 =N），只告警。
            hard = frozenset((cs.sense, expect)) == frozenset(("<=", ">="))
            rep.issues.append(Issue(
                "GROUNDING_SENSE_MISMATCH", SEV_BLOCKING if hard else SEV_WARNING,
                f"约束 {cs.name} 方向可疑：原文『{sent.strip()[:40]}…』含『{hit}』宜为 {expect}，"
                f"模型写的是 {cs.sense}" + ("" if hard else "（等式收紧，可能是有意为之）"),
                {"constraint": cs.name, "model_sense": cs.sense, "expected": expect,
                 "reversal": hard, "sentence": sent.strip()}))
            break
    rep.matched["sense_checked"] = checked

    # ---- 4. 离散性守恒：两个方向都要查
    # 方向 A（原有）：原文有离散量词，变量却 continuous → 漏了整数性断言。
    # 方向 B（本次补）：原文只有度量单位（每吨/每千克…）且没出现离散量词，
    #   变量却是 integer/binary → **模型擅自整数化**。
    #   这条不是洁癖，是 bridge 跑分实测抓出来的漏检：prod2c-009 题干「每吨甲利润3元」，
    #   大模型把两个变量设成 integer，最优值 109.0 而参考（连续）是 111.304 ——
    #   模型自洽、可解、有界，一致性校验全绿，而当时只查方向 A 的忠实性校验**完全静默**。
    #   只报 warning：整数化在某些题目里是题意要的（"必须整吨装车"），
    #   纯文本推不出唯一答案时不下阻断结论（与修复环"证据不唯一不动手"同一条纪律）。
    if any(t in text for t in DISCOURSE_TOKENS):
        for v in spec.variables:
            if v.type == "continuous" and v.lower == 0:
                rep.issues.append(Issue(
                    "GROUNDING_INTEGRALITY_HINT", SEV_WARNING,
                    f"原文出现离散量词，变量 {v.name} 却设为 continuous（计数类量应为 integer）",
                    {"var": v.name}))
    else:
        hint = MEASURE_UNIT_RE.search(text)
        if hint and "整数" not in text:
            for v in spec.variables:
                if v.type in ("integer", "binary"):
                    rep.issues.append(Issue(
                        "GROUNDING_INTEGRALITY_OVERREACH", SEV_WARNING,
                        f"原文按度量单位计量（『每{hint.group(1)}…』）且全文无离散量词，"
                        f"变量 {v.name} 却被设为 {v.type} —— 擅自整数化会压低可行域、改变最优值",
                        {"var": v.name, "model_type": v.type, "unit": hint.group(1)}))

    # ---- 5. 系数-活动锚定：这个数字在原文里到底挂在哪个活动身上
    # 动机是实测数据：注入 harness 里"两活动系数互换"这一类 **25/25 全漏** ——
    # 互换不改变模型出现的数字**集合**，所以第 1/2 项守恒检查原理上看不见它。
    # 补的是一层更强的守恒：数字与主语的**邻接关系**也要守恒。
    # 只有当"含该数字的从句里出现了别的活动名、却没有本活动名"时才报，避免误伤
    # （例如"维生素2克"这类不带活动主语的从句，无法定位归属，就不判）。
    var_names = [v.name for v in spec.variables]
    owners = _num_owners(text, var_names)
    # 带**位置**标签：修复方需要知道这个系数属于哪条约束，才能在同一条约束内重排归属。
    # 早期只记了 var/coef，repair 拿到 issue 却不知道改哪儿，白报一次警。
    pairs: list[tuple[str, float, str]] = [(k, val, "objective") for k, val in spec.objective.items()]
    for cs in spec.constraints:
        pairs.extend((k, val, cs.name) for k, val in cs.coefficients.items())
    anchor_checked, anchor_seen = 0, set()
    for vn, num, where in pairs:
        if abs(num - 1.0) <= 1e-9 or num == 0.0 or (vn, num, where) in anchor_seen:
            continue
        cand = owners.get(num)
        if not cand:
            continue          # 原文没把这个数绑给任何活动，无法定位归属 -> 不判
        anchor_seen.add((vn, num, where))
        anchor_checked += 1
        if vn in cand:
            continue          # 该数确实可能属于本活动
        rep.issues.append(Issue(
            "GROUNDING_COEFF_ANCHOR_MISMATCH", SEV_BLOCKING,
            f"系数 {num} 挂在 {vn} 上，但原文里带 {num} 的句子说的是 {sorted(cand)}（疑似系数张冠李戴）",
            {"var": vn, "coef": num, "constraint": None if where == "objective" else where,
             "where": where, "text_says": sorted(cand),
             "sentences": [f.strip() for f in _fragments_with(text, num)][:3]}))
    rep.matched["anchor_checked"] = anchor_checked
    rep.matched["anchor_grounded"] = len(anchor_seen)
    return rep
