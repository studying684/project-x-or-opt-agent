"""规则解析后端（确定性中文文法）—— 项目 X 的双后端之一，见 parsers.py 顶注。

它的价值**不在"能读懂中文"**，而在两点：
  * 免费、可复现、零外部依赖 —— 让校验层与评测指标当天就能跑通；
  * 作为 **对照基线**：LLM 后端必须证明"比规则强"才值得花算力，这是评测的第二根轴。

诚实边界（README 会重申一遍）：本文法覆盖评测集所用的句式族，因此 rule 后端在同分布
题上分数偏高是**构造性事实**，不是能力上限。跨句式/口语化题会失败 —— 评测集专门留了
held-out 难题族来暴露它，指标分组呈现，不混在一起自夸。
"""

from __future__ import annotations

import re

from .parsers import ParseResult
from .schema import ConstraintSpec, ProblemSpec, VarSpec

#: 活动名：中文序号（甲乙丙…）与拉丁字母都常见
ACT_CHARS = "甲乙丙丁戊己庚辛ABCDXYZ"

OBJ_WORDS = {"利润": "maximize", "收益": "maximize", "产值": "maximize", "毛利": "maximize",
             "成本": "minimize", "费用": "minimize", "耗费": "minimize"}
#: 资源存量词 -> "<="。与 grounding.DIRECTION_HINTS 同源，两处漂移会让校验自相矛盾
TOTAL_WORDS = ("共有", "不超过", "最多", "至多", "仅有", "限制为", "现有", "拥有", "总计", "总量",
               "可用", "共")
MIN_WORDS = ("不少于", "不低于", "必须满足", "至少需要", "要保证", "不得少于", "至少", "最少")

NUM = r"(\d+(?:\.\d+)?)"
NUM_CORE = r"\d+(?:\.\d+)?"
#: 成分名：非数字、非空白、非各类标点（顿号"、"必须排除，否则"克、维生素"会被当成一个名字）
NUT_NAME = r"([^\d\s,.;、]+?)"
#: 计量单位字符类（句式匹配用，不分可分性）
U = "件台千克吨单位小时亩人辆箱份批次"
#: 离散量词：只有这些让变量变成 integer。"每千克/每吨/每小时"是可分的，判成整数会把
#: LP 悄悄变成 MIP，最优值从 8.667 跳到 9 —— 这类错校验层抓不到（模型自洽），必须在这儿挡住。
DISCRETE_U = "件台辆箱人份批次顿趟座架根张"


def parse_rule(text: str, *, name_hint: str = "auto_model") -> ParseResult:
    """把中文题意解成 ProblemSpec。

    解不动时返回 ok=False + 具体原因，**绝不硬猜出一个看起来完整的错模型** ——
    宁可承认没读懂，也不要产出一个自洽但偏离题意的模型（那正是幻觉的形态）。
    """
    t = (text.replace("，", ",").replace("。", ".").replace("；", ";")
             .replace("（", "(").replace("）", ")"))

    acts = _find_activities(t)
    if not acts:
        return ParseResult(False, None, "rule", error="未识别决策变量（找不到'生产X'类声明）")

    obj = _find_objective(t, acts)
    if not obj:
        return ParseResult(False, None, "rule", error="未识别目标系数（找不到'利润/成本'类声明）")

    cons, warns = _find_constraints(t, acts)
    if not cons:
        return ParseResult(False, None, "rule", error="未识别任何约束（资源/需求限制均未匹配）")

    sense = _infer_sense(t)
    dtype = "integer" if _is_discrete(t) else "continuous"
    variables = [VarSpec(name=a, type=dtype, lower=0, description=f"{a} 的产量") for a in acts]
    spec = ProblemSpec(name=name_hint, sense=sense, variables=variables, objective=obj,
                       constraints=cons, notes="; ".join(warns))
    return ParseResult(True, spec, "rule")


# ============================================================ 句法片段
def _find_activities(t: str) -> list[str]:
    """识别决策变量。

    第一版只认"生产X"，结果配餐题"需要甲、乙两种食材"整个识别不出来（测试抓到）。
    现在两层兜底：
      ① 动词 + 列举："生产/需要/使用/采购/配备/种植/运输/加工 甲、乙(两)种"
      ② 从句补全："每[单位]X" —— 防 ① 只列了前两个漏掉第三个
    """
    out: list[str] = []
    verbs = "生产|需要|使用|采购|配备|种植|运输|加工|销售|调配"
    for m in re.finditer(f"(?:{verbs})([{ACT_CHARS}](?:[、,和与][{ACT_CHARS}])*)", t):
        for g in re.split(r"[、,和与]", m.group(1)):
            if g and g not in out:
                out.append(g)
    for m in re.finditer("每[" + U + "]{0,3}([" + ACT_CHARS + "])", t):
        if m.group(1) not in out:
            out.append(m.group(1))
    # ①漏网时的最后兜底："甲、乙两种" 这种没有动词前缀的裸列举
    if not out:
        for m in re.finditer(f"([{ACT_CHARS}](?:[、,和与][{ACT_CHARS}])+)(?:两|三|[0-9])?种", t):
            for g in re.split(r"[、,和与]", m.group(1)):
                if g and g not in out:
                    out.append(g)
    return out[:6]


def _find_objective(t: str, acts: list[str]) -> dict[str, float]:
    """"每件甲利润5元"/"甲利润为5元"/"甲的成本3元" -> {甲: 5}。"""
    coeffs: dict[str, float] = {}
    for a in acts:
        for word in OBJ_WORDS:
            pats = [f"每[{U}]{{0,3}}{a}.{{0,6}}?{word}[为是]?[:：]?{NUM}",
                    f"{a}[的]?{word}[为是]?[:：]?{NUM}"]
            for pat in pats:
                m = re.search(pat, t)
                if m:
                    coeffs[a] = float(m.group(1))
                    break
            if a in coeffs:
                break
    return coeffs


def _infer_sense(t: str) -> str:
    for word, sense in OBJ_WORDS.items():
        if word in t:
            return sense
    return "maximize"


def _find_constraints(t: str, acts: list[str]) -> tuple[list[ConstraintSpec], list[str]]:
    """主力句式："原料共24单位，每件甲耗6单位、每件乙耗4单位"。"""
    cons: list[ConstraintSpec] = []
    warns: list[str] = []
    seen: set[float] = set()

    # 存量词按长度降序：先匹配"共有"再匹配"共"，否则短词会吃掉长词导致错位
    # 必须用 (?:) 包住交替 —— 裸写 "A|B|C" + NUM 会被解析成 "A 或 B 或 C(NUM)"，
    # 数字组只绑在最后一个分支上，前几个分支匹配时 group(1) 是 None（实测踩过）。
    total_alt = "(?:" + "|".join(re.escape(w) for w in sorted(TOTAL_WORDS, key=len, reverse=True)) + ")"
    for m in re.finditer(total_alt + NUM, t):
        rhs = float(m.group(1))
        if rhs in seen:
            continue
        window = t[m.end(): m.end() + 260]
        coeffs: dict[str, float] = {}
        for a in acts:
            # 耗量动词必须是**多字**候选：题干写"每件甲消耗5"，而 [消耗用需] 只吃一个字，
            # 匹配到"消"后要求紧跟数字就撞上"耗" —— 整个资源族因此全军覆没（评测集 45 题实测抓到）。
            am = re.search(f"每[{U}]{{0,3}}{a}(?:消耗|耗用|耗|用|需){NUM}", window)
            if am:
                coeffs[a] = float(am.group(1))
        if not coeffs:
            warns.append(f"总量 {rhs} 未配到活动耗量，疑似漏建约束")
            continue
        seen.add(rhs)
        cons.append(ConstraintSpec(name=f"res_{len(cons) + 1}", coefficients=coeffs, sense="<=",
                                   rhs=rhs, description=f"资源上限 {rhs}"))

    # ---- 成分/营养族（最小化问题的经典句式）：
    #      "每千克甲含蛋白质5克、维生素2克" + "至少需要蛋白质10克、维生素12克"
    #      这是二维系数矩阵，跟资源族结构不同，必须单独解，否则会退化成错误的单变量下限约束。
    nutrient = _find_nutrient_constraints(t, acts)
    if nutrient:
        cons.extend(nutrient)

    # 需求下限："甲的销量至少10件" / "至少生产甲10件"
    min_alt = "(?:" + "|".join(re.escape(w) for w in sorted(MIN_WORDS, key=len, reverse=True)) + ")"
    for a in acts:
        for m in re.finditer(f"{a}.{{0,8}}?({min_alt}){NUM}", t):
            cons.append(ConstraintSpec(name=f"dem_{a}_{len(cons) + 1}", coefficients={a: 1.0},
                                       sense=">=", rhs=float(m.group(2)), description=f"{a} 最低需求"))
        for m in re.finditer(f"({min_alt}).{{0,8}}?{a}[的]?[产销量]?{NUM}", t):
            cons.append(ConstraintSpec(name=f"dem_{a}_{len(cons) + 1}", coefficients={a: 1.0},
                                       sense=">=", rhs=float(m.group(2)), description=f"{a} 最低需求"))
    return cons, warns


def _window_from(t: str, start: int) -> str:
    """从 start 起取一段从句：遇句号/分号（句子结束）或下一个"每"（下一活动从句）即停。

    不用标点做终止是因为顿号/逗号在中文字题里 interchangeable，靠标点切迟早丢项。
    "每"是活动从句的唯一开启词，切在它前面既不误吞也不漏项。
    """
    stop = len(t)
    for i, ch in enumerate(t[start:], start):
        if ch in ".;":
            stop = i
            break
    nxt = t.find("每", start)
    if nxt != -1 and nxt < stop:
        stop = nxt
    return t[start:stop]


def _find_nutrient_constraints(t: str, acts: list[str]) -> list[ConstraintSpec]:
    """解"成分矩阵"：每单位活动含多少成分 + 每成分最低需求量 -> 一组 ">=" 约束。

    句式："每千克甲含蛋白质5克、维生素2克 …… 至少需要蛋白质10克、维生素12克"
    结构上是二维的（活动 × 成分），跟资源族不同源，所以单独一支。
    解不出来返回空列表，让上层按"未识别约束"处理 —— 不硬猜。
    """
    # 1) 各活动的成分含量
    content: dict[str, dict[str, float]] = {}
    nut_names: list[str] = []
    for a in acts:
        m = re.search(f"每[{U}]{{0,3}}{a}含", t)
        if not m:
            continue
        for name, val in re.findall(NUT_NAME + "(" + NUM_CORE + ")", _window_from(t, m.end())):
            name = name.strip("、和与 ")
            if not name:
                continue
            content.setdefault(a, {})[name] = float(val)
            if name not in nut_names:
                nut_names.append(name)
    if not content or not nut_names:
        return []

    # 2) 成分需求下限：定位"至少…"之后到句尾的窗口，只认已知的成分名（避免把"最小化"里的数字误收）
    req: dict[str, float] = {}
    min_alt = "(?:" + "|".join(re.escape(w) for w in sorted(MIN_WORDS, key=len, reverse=True)) + ")"
    for m in re.finditer(min_alt, t):
        for name, val in re.findall(NUT_NAME + "(" + NUM_CORE + ")", _window_from(t, m.end())):
            name = name.strip("、和与 ")
            if name in nut_names:
                req[name] = float(val)
    if not req:
        return []

    cons: list[ConstraintSpec] = []
    for name in nut_names:
        if name not in req:
            continue
        coeffs = {a: content[a][name] for a in acts if a in content and name in content[a]}
        if not coeffs:
            continue
        cons.append(ConstraintSpec(name=f"nut_{len(cons) + 1}", coefficients=coeffs, sense=">=",
                                   rhs=req[name], description=f"{name} 至少 {req[name]}"))
    return cons


def _is_discrete(t: str) -> bool:
    """出现"件/台/辆/箱"等离散量词，或明说"整数/取整" -> 按 MIP 建模。"""
    return bool(re.search(r"取整|整数|离散", t)) or bool(re.search(f"每[{DISCRETE_U}]", t))
