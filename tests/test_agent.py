"""自修正环测试：每一类修复都要"有证据才动手"，也要真能把模型修回参考值。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opt_agent.agent import diagnose_infeasible, repair, run_agent
from opt_agent.builder import solve
from opt_agent.grounding import check_grounding
from opt_agent.schema import ProblemSpec
from opt_agent.validator import validate

PROD = ("某工厂计划生产甲、乙两种产品。每件甲利润10元，每件乙利润8元。"
        "原料共有83单位，每件甲消耗5、每件乙消耗1；"
        "设备工时共有63小时，每件甲消耗1、每件乙消耗6。问各产品各生产多少，可使总利润最大？")


def _spec(**over) -> ProblemSpec:
    base = {"name": "p", "sense": "maximize",
            "variables": [{"name": "甲", "type": "integer", "lower": 0},
                          {"name": "乙", "type": "integer", "lower": 0}],
            "objective": {"甲": 10.0, "乙": 8.0},
            "constraints": [
                {"name": "res_1", "coefficients": {"甲": 5.0, "乙": 1.0}, "sense": "<=", "rhs": 83.0},
                {"name": "res_2", "coefficients": {"甲": 1.0, "乙": 6.0}, "sense": "<=", "rhs": 63.0}]}
    d = dict(base)
    d.update(over)
    return ProblemSpec.from_dict(d)


def test_agent_solves_clean_model_in_one_round():
    out = run_agent(PROD, backend="rule")
    assert out.ok and out.rounds == 1, [a.blocking for a in out.attempts]
    assert out.result.objective_value > 0


def test_sense_reversal_is_repaired_back():
    spec = _spec()
    spec.constraints[0].sense = ">="
    v, g = validate(spec, solve(spec)), check_grounding(spec, PROD)
    acts = repair(spec, PROD, v, g)
    assert any("方向回修" in a for a in acts), acts
    assert spec.constraints[0].sense == "<="


def test_coeff_swap_is_reattributed():
    spec = _spec()
    spec.constraints[0].coefficients = {"甲": 1.0, "乙": 5.0}   # 与原文相反的挂法
    v, g = validate(spec, solve(spec)), check_grounding(spec, PROD)
    acts = repair(spec, PROD, v, g)
    assert any("系数归属重排" in a for a in acts), acts
    assert spec.constraints[0].coefficients == {"甲": 5.0, "乙": 1.0}


def test_phantom_coefficient_is_scaled_back():
    spec = _spec()
    spec.objective["乙"] = 80.0          # 8 抄成 80：原文里只有 8 能对上（唯一候选）
    v, g = validate(spec, solve(spec)), check_grounding(spec, PROD)
    acts = repair(spec, PROD, v, g)
    assert any("目标系数" in a for a in acts), acts
    assert spec.objective["乙"] == 8.0


def test_phantom_without_unique_candidate_is_left_alone():
    """100 既可能是 10 抄错、也可能是 1 抄错 —— 候选不唯一时修复器必须收手。"""
    spec = _spec()
    spec.objective["甲"] = 100.0
    v, g = validate(spec, solve(spec)), check_grounding(spec, PROD)
    acts = [a for a in repair(spec, PROD, v, g) if "目标系数" in a]
    assert acts == [], acts
    assert spec.objective["甲"] == 100.0


def test_missing_bound_is_restored():
    spec = ProblemSpec.from_dict({
        "name": "p", "sense": "maximize",
        "variables": [{"name": "甲", "type": "continuous", "lower": None},
                      {"name": "乙", "type": "continuous", "lower": 0}],
        "objective": {"甲": 10.0, "乙": 8.0},
        "constraints": [{"name": "res_1", "coefficients": {"甲": 5.0, "乙": 1.0},
                         "sense": "<=", "rhs": 83.0}]})
    res = solve(spec)
    assert res.status == "Unbounded", "漏下界让 乙 可以无限大 —— 正是这类题的真实翻车方式"
    v, g = validate(spec, res), check_grounding(spec, PROD)
    acts = repair(spec, PROD, v, g)
    assert any("补下界" in a for a in acts), acts
    assert solve(spec).ok


def test_repair_refuses_to_guess_when_evidence_is_ambiguous():
    """原文里根本没有的数字（无从对照），修复器必须**什么都不做**，
    而不是编一个"看起来合理"的数 —— 这是与"让模型再试一次"的分水岭。"""
    spec = _spec()
    spec.constraints[0].rhs = 77.0          # 77 不在原文数字里，且 77/10, 77*10 也不在
    v, g = validate(spec, solve(spec)), check_grounding(spec, PROD)
    assert "GROUNDING_PHANTOM_NUMBER" in g.blocking_codes
    acts = [a for a in repair(spec, PROD, v, g) if "右端" in a]
    assert acts == [], f"不该凭空修: {acts}"
    assert spec.constraints[0].rhs == 77.0


def test_infeasible_is_diagnosed_not_silently_relaxed():
    spec = ProblemSpec.from_dict({
        "name": "p", "sense": "maximize",
        "variables": [{"name": "甲", "type": "continuous", "lower": 0}],
        "objective": {"甲": 1.0},
        "constraints": [{"name": "lo", "coefficients": {"甲": 1.0}, "sense": ">=", "rhs": 10.0},
                        {"name": "hi", "coefficients": {"甲": 1.0}, "sense": "<=", "rhs": 3.0}]})
    res = solve(spec)
    assert res.status == "Infeasible"
    cul = diagnose_infeasible(spec)
    assert cul == ["lo"], cul          # 摘掉 hi 只剩 甲>=10 → 无界，不算"恢复可行"
    assert spec.constraints[0].rhs == 10.0, "诊断不得改动原模型"
