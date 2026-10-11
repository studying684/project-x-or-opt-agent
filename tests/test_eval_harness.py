"""评测 harness 自身的完整性测试。

这些测试不测优化 Agent，测的是"我用来产出简历数字的那把尺子有没有弯"。
起因：注入 harness 曾因 to_dict() 浅拷贝而把畸形写回参考模型，
25 条 bound_drop 被误记为 schema 拦截，拦截率虚高 —— 数字好看但假。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.dataset import build_dataset
from eval.run_eval import eval_injection, mutate
from opt_agent.builder import solve
from opt_agent.grounding import check_grounding
from opt_agent.schema import ProblemSpec


def test_reference_models_survive_injection_untouched():
    """跑完注入 harness，每题的参考模型必须与开跑前逐字节相同。"""
    items = build_dataset()[:6]
    before = [copy.deepcopy(it.ref) for it in items]
    eval_injection(items, limit_per_type=4)
    for it, snap in zip(items, before):
        assert it.ref == snap, f"{it.id} 的参考模型被注入过程改脏了（浅拷贝别名泄漏）"


def test_mutate_returns_model_without_touching_input():
    items = build_dataset()[:1]
    ref = ProblemSpec.from_dict(items[0].ref)
    snapshot = ref.to_dict()
    spec, changed = mutate(ref, "phantom_var", 1)
    assert ref.to_dict() == snapshot, "mutate 修改了入参 spec"


def test_direction_reversal_is_blocking_but_equality_is_warning():
    """<= <-> >= 是必然错（blocking）；>= <-> == 是合法收紧（warning）。
    上一版用 frozenset 去查 tuple 集合，hard 恒为 False，两类全被降级。"""
    text = "某厂生产甲、乙。每件甲利润5元，每件乙利润4元。原料共有24单位，每件甲消耗6、每件乙消耗4。求最大利润。"
    good = ProblemSpec.from_dict({
        "name": "t", "sense": "maximize",
        "variables": [{"name": "甲", "type": "continuous", "lower": 0},
                      {"name": "乙", "type": "continuous", "lower": 0}],
        "objective": {"甲": 5.0, "乙": 4.0},
        "constraints": [{"name": "res", "coefficients": {"甲": 6.0, "乙": 4.0},
                         "sense": "<=", "rhs": 24.0}]})
    assert check_grounding(good, text).blocking_codes == []

    flipped = ProblemSpec.from_dict(good.to_dict())
    flipped.constraints[0].sense = ">="
    g = check_grounding(flipped, text)
    sense = [i for i in g.issues if i.code == "GROUNDING_SENSE_MISMATCH"]
    assert sense and sense[0].severity == "blocking", "方向反转必须是 blocking"

    tightened = ProblemSpec.from_dict(good.to_dict())
    tightened.constraints[0].sense = "=="
    g2 = check_grounding(tightened, text)
    s2 = [i for i in g2.issues if i.code == "GROUNDING_SENSE_MISMATCH"]
    assert s2 and s2[0].severity == "warning", "等式收紧只能是告警，不能误杀"


def test_unit_coefficient_is_not_a_phantom_number():
    """建模补出来的单位系数 1.0 不该被当成幻觉数字（曾造成 13% 误报）。"""
    text = "某食堂配营养餐，需要甲、乙两种食材，每千克甲成本2元，每千克乙成本3元，每千克甲含蛋白质5克，每千克乙含蛋白质1克。一份餐至少需要蛋白质10克。要求成本最小。"
    spec = ProblemSpec.from_dict({
        "name": "d", "sense": "minimize",
        "variables": [{"name": "甲", "type": "continuous", "lower": 0},
                      {"name": "乙", "type": "continuous", "lower": 0}],
        "objective": {"甲": 2.0, "乙": 3.0},
        "constraints": [{"name": "nut", "coefficients": {"甲": 1.0, "乙": 1.0},
                         "sense": ">=", "rhs": 10.0}]})
    g = check_grounding(spec, text)
    assert "GROUNDING_PHANTOM_NUMBER" not in g.blocking_codes


# ------------------------------------------------------ 整数性守恒的反方向
# 这条检查是 bridge（真实大模型）跑分实测**逼出来的**：prod2c-009 题干「每吨甲利润3元」，
# 大模型把变量设成 integer，最优值 109.0 而连续参考模型是 111.304。
# 当时离散性检查只有"原文离散 → 模型必须整数"这一个方向，反向完全静默。
_MEASURE_TEXT = ("某工厂计划生产甲、乙两种产品。每吨甲利润3元，每吨乙利润5元。"
                 "原料共有60单位，每吨甲消耗1、每吨乙消耗3；"
                 "设备工时共有85小时，每吨甲消耗8、每吨乙消耗1。问各产品各生产多少，可使总利润最大？")


def _prod2c(var_type: str) -> ProblemSpec:
    return ProblemSpec.from_dict({
        "name": "p", "sense": "maximize",
        "variables": [{"name": "甲", "type": var_type, "lower": 0},
                      {"name": "乙", "type": var_type, "lower": 0}],
        "objective": {"甲": 3.0, "乙": 5.0},
        "constraints": [
            {"name": "r1", "coefficients": {"甲": 1.0, "乙": 3.0}, "sense": "<=", "rhs": 60.0},
            {"name": "r2", "coefficients": {"甲": 8.0, "乙": 1.0}, "sense": "<=", "rhs": 85.0}]})


def test_sneaky_integerization_on_measure_unit_text_is_flagged():
    """按吨计量却整数化 = 擅自收紧可行域，必须报警（但只到 warning）。"""
    g = check_grounding(_prod2c("integer"), _MEASURE_TEXT)
    hits = [i for i in g.issues if i.code == "GROUNDING_INTEGRALITY_OVERREACH"]
    assert len(hits) == 2, "两个擅自整数化的变量都该点名"
    assert g.blocking_codes == [], "整数化可能是题意要的，不许阻断"
    assert check_grounding(_prod2c("continuous"), _MEASURE_TEXT).issues == []


def test_explicit_integer_wording_or_discrete_unit_suppresses_overreach():
    """原文自己说"必须整数"、或出现离散量词时，不许再报擅自整数化。"""
    assert [i for i in check_grounding(_prod2c("integer"), _MEASURE_TEXT + "产量必须为整数。").issues
            if i.code == "GROUNDING_INTEGRALITY_OVERREACH"] == []
    discrete = _MEASURE_TEXT.replace("每吨", "每件")
    assert [i for i in check_grounding(_prod2c("integer"), discrete).issues
            if i.code == "GROUNDING_INTEGRALITY_OVERREACH"] == []


def test_no_dataset_reference_model_trips_the_new_warning():
    """新增检查在 100 道**正确模型**上一律不响 —— 否则"正确模型误报率 0%"就是被自己作弊抬上去的。"""
    for it in build_dataset():
        codes = [i.code for i in check_grounding(ProblemSpec.from_dict(it.ref), it.text).issues]
        assert "GROUNDING_INTEGRALITY_OVERREACH" not in codes, f"{it.id} 的正确模型被新检查误伤"
