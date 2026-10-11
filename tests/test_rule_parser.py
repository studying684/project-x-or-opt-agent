"""解析层冒烟测试：规则后端必须把标准题型解成正确的模型。

跑法：pytest -q  或  python tests/test_rule_parser.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opt_agent.builder import solve            # noqa: E402
from opt_agent.grounding import check_grounding  # noqa: E402
from opt_agent.rule_parser import parse_rule    # noqa: E402
from opt_agent.validator import validate        # noqa: E402

TEXT_PROD = ("某工厂生产甲、乙两种产品，每件甲利润5元，每件乙利润4元。"
             "原料共有24单位，每件甲耗6单位、每件乙耗4单位；"
             "设备工时共有6小时，每件甲耗1小时、每件乙耗2小时。求最大利润。")

TEXT_DIET = ("某食堂要配一份营养餐，需要甲、乙两种食材。每千克甲成本2元，每千克乙成本2.5元。"
             "每千克甲含蛋白质5克、维生素2克，每千克乙含蛋白质1克、维生素4克。"
             "一份餐至少需要蛋白质10克、维生素12克。要求成本最小。")


def test_parse_prod_structure():
    r = parse_rule(TEXT_PROD)
    assert r.ok, r.error
    spec = r.spec
    assert spec.sense == "maximize"
    assert {v.name for v in spec.variables} == {"甲", "乙"}
    assert spec.objective == {"甲": 5.0, "乙": 4.0}
    # 两条资源约束：24 与 6
    rhss = sorted(c.rhs for c in spec.constraints)
    assert rhss == [6.0, 24.0], rhss
    mats = [c for c in spec.constraints if c.rhs == 24.0][0]
    assert mats.coefficients == {"甲": 6.0, "乙": 4.0}
    assert mats.sense == "<="


def test_solve_prod_matches_textbook_optimum():
    """手算基准：max 5x+4y s.t. 6x+4y<=24, x+2y<=6, x,y>=0 整数 -> 最优 20（x=4,y=0）。

    线性松弛最优是 21（x=3,y=1.5），整数间隙 1 —— 这条测试同时在守"整数性没被悄悄松弛掉"。
    """
    spec = parse_rule(TEXT_PROD).spec
    res = solve(spec)
    assert res.ok, res.error
    assert res.objective_value == 20.0, res.objective_value
    assert res.solution["甲"] == 4.0 and res.solution["乙"] == 0.0


def test_pipeline_clean_has_no_false_positive():
    """正确模型必须零告警 —— 假阳性是忠实性校验层的命门，回归时第一时间守住房。"""
    spec = parse_rule(TEXT_PROD).spec
    res = solve(spec)
    assert validate(spec, res).passed
    g = check_grounding(spec, TEXT_PROD)
    assert not [i for i in g.issues if i.severity == "blocking"], [i.message for i in g.issues]


def test_parse_diet_minimize():
    r = parse_rule(TEXT_DIET)
    assert r.ok, r.error
    assert r.spec.sense == "minimize"
    assert r.spec.objective == {"甲": 2.0, "乙": 2.5}
    # 两条 ">=" 营养下限
    assert all(c.sense == ">=" for c in r.spec.constraints), [(c.sense, c.rhs) for c in r.spec.constraints]
    res = solve(r.spec)
    assert res.ok
    # 线性松弛最优 8.6667（与 builder 手工验证一致）
    assert abs(res.objective_value - 8.6666666667) < 1e-6


def test_rule_parser_refuses_instead_of_guessing():
    """读不懂的题必须 ok=False，而不是硬编一个自洽的错模型。"""
    r = parse_rule("今天天气不错，我们去公园散步吧。")
    assert not r.ok
    assert r.error
