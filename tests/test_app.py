"""界面层测试。

存在的理由：app.py 里 markdown 表头被误写成一个 tuple，handler 一跑就 TypeError —
纯逻辑测试全绿、界面全崩，这类问题只有把 handler 当函数调一遍才看得见。
另外钉住两条口径：示例题干必须逐字来自评测集（演示的题=跑分的题），
以及"注入错误→自愈"按钮的结论方向必须与 metrics.json 一致。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app                                                  # noqa: E402
from eval.dataset import build_dataset                       # noqa: E402


def test_examples_are_verbatim_from_dataset():
    texts = {i.text for i in build_dataset()}
    for name, t in app.EXAMPLES.items():
        assert t in texts, f"界面示例 {name} 不是评测集原文"


def test_in_grammar_examples_render_solution():
    by_text = {i.text: i for i in build_dataset()}
    for name, t in app.EXAMPLES.items():
        sol, chk, spec, traj = app.full_run(t, "rule")
        assert "请在左侧输入题干" not in sol
        if by_text[t].rule_parseable:
            assert "目标函数值" in sol, f"{name} 文法内却没出解：{sol[:90]}"
            assert isinstance(spec, dict) and "variables" in spec
            assert "检查 code" in chk, f"{name} 检查报告没渲染出来"
        else:
            assert "链路未通过" in sol, f"{name} 应如实拒答而不是硬凑：{sol[:90]}"


def test_inject_button_recovers_reference_optimum():
    chk, spec, sol = app.inject_and_recover(app.EXAMPLES[app.DEFAULT], "sense_flip")
    assert "GROUNDING_SENSE_MISMATCH" in chk, chk[:160]
    assert "已回到参考最优值" in chk, chk[:200]


def test_inject_button_reports_uncaught_honestly():
    """系数互换之外仍有原理性漏检（同值互换）；按钮不许把它说成"拦下了"。"""
    chk, _, _ = app.inject_and_recover(app.EXAMPLES[app.DEFAULT], "drop_constraint")
    assert "没拦住" in chk or "GROUNDING_DROPPED_NUMBER" in chk, chk[:160]


def test_ui_builds():
    assert type(app.build()).__name__ == "Blocks"
