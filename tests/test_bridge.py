"""bridge 后端与 run_eval 增量合并的回归测试。

这些测试全部**不碰真实客户端**（桥的调用一律 monkeypatch 掉）。
它们钉的是四件这次真的翻过/差点翻过的事：
1. prompt 必须单行 —— 多行会被桥的回读比对判成"注入未生效"，整批发不动；
2. bridge 与 llm 后端共用同一份 prompt 契约 —— 否则两边的分数不可比；
3. 命中缓存不得再发一次真实调用 —— 重跑烧的是日抛额度；
4. 跑子集时 metrics.json 要**增量合并**，且延迟要取后端自报值。
   这两个都是会静默把简历数字写错的类型：前者冲掉已入库的 rule 证据，
   后者把缓存命中的 18ms 报成"LLM 解析延迟"。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.dataset import build_dataset
from opt_agent import bridge as bridge_mod
from opt_agent.bridge import build_prompt, parse_bridge
from opt_agent.parsers import LLM_SYSTEM_PROMPT, ParseResult
from opt_agent.schema import ProblemSpec


@pytest.fixture()
def kp1():
    return next(i for i in build_dataset() if i.family == "knapsack")


# ---------------------------------------------------------------- prompt 契约
def test_bridge_prompt_is_single_line(kp1):
    """桥侧硬约束：换行会让注入校验失败，整批调用直接不动。"""
    p = build_prompt(kp1.text)
    assert "\n" not in p and "\r" not in p, "prompt 含换行，桥会判『注入未生效』"
    assert len(p) > 200, "压平后不该把内容也压没了"


def test_bridge_prompt_shares_the_llm_contract(kp1):
    """与 parse_llm 同契约：system prompt 的关键条款要原样在，题干要在。"""
    p = build_prompt(kp1.text)
    for clause in ["所有数字必须逐字来自题目原文", "type 必须是 integer", "只输出 JSON"]:
        assert clause in LLM_SYSTEM_PROMPT and clause in p
    assert kp1.text[:20] in p
    # 带 ReAct 反馈时，"只改这几处"的约束必须在（防越修越坏）
    p2 = build_prompt(kp1.text, feedback=["GROUNDING_SENSE_MISMATCH: 第2条约束方向反了"])
    assert "只修这些问题" in p2 and "GROUNDING_SENSE_MISMATCH" in p2


# ---------------------------------------------------------------- 缓存与失败
def test_cache_hit_never_calls_the_bridge(kp1, tmp_path, monkeypatch):
    monkeypatch.setattr(bridge_mod, "ask",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("重跑不该再烧额度")))
    cache = tmp_path / "raw"
    cache.mkdir()
    spec = ProblemSpec.from_dict(kp1.ref)
    (cache / f"{kp1.id}.json").write_text(
        json.dumps({"rc": 0, "answer": json.dumps(spec.to_dict(), ensure_ascii=False),
                    "latency_sec": 77.7}, ensure_ascii=False), encoding="utf-8")
    pr = parse_bridge(kp1.text, item_id=kp1.id, cache_dir=cache)
    assert pr.ok and pr.spec is not None
    assert pr.latency_sec == pytest.approx(77.7), "缓存要带回首次真实调用的延迟，不能变成 0"


def test_unanswered_call_is_an_explicit_infra_failure(kp1, monkeypatch):
    """桥没吐正文时不许静默当"模型列错了"：错误原因必须写清是基础设施。"""
    monkeypatch.setattr(bridge_mod, "ask", lambda *a, **k: (4, "", "[X] 注入未生效"))
    pr = parse_bridge(kp1.text, cache_dir=None, retry=0)
    assert not pr.ok and "桥未返回正文" in pr.error


# ---------------------------------------------------------------- 取正文竞态
def test_ask_waits_out_the_thinking_phase(monkeypatch):
    """kp-003 实测翻车点：客户端「正在思考…」时正文长度不变，桥判"答完了"，
    我抓到空 markdown 块，于是把一次基础设施竞态记成了模型失分。
    ask() 现在要等进行中标记消失 + JSON 看起来完整才收。"""
    rounds = [("[]", "深度思考 正在思考... 22.8s"),          # 还在想，正文空
              ('["{\\"x\\": 1}"]', '深度思考 31.9s {"x": 1}')]  # 想完了，正文齐


    class FakeCDP:
        def close(self):
            pass

    class Fake:
        idx = 0

        @staticmethod
        def cmd_clickxy(*a):
            return 0

        @staticmethod
        def cmd_ask(*a, **k):
            return 0

        @staticmethod
        def connect_app(*a):
            return (FakeCDP(), None)


        @staticmethod
        def js(cdp, expr, timeout=30):
            blocks, body = rounds[min(Fake.idx, len(rounds) - 1)]
            if "document.body.innerText" in expr:      # 每轮以读整页文本收尾
                Fake.idx += 1
            return blocks if "markdown" in expr else body

    monkeypatch.setattr(bridge_mod, "_client", lambda: Fake)
    rc, answer, log = bridge_mod.ask("p", new_task=True, poll=0.01, extra_wait=5.0)
    assert rc == 0
    assert answer == '{"x": 1}', f"思考阶段就收工了：{answer!r} / {log[-200:]}"


# ---------------------------------------------------------------- 增量合并
def test_subset_run_merges_and_keeps_rule_evidence(kp1, tmp_path, monkeypatch):
    """跑 bridge 子集时，已入库的 rule 分数与 200 条注入明细必须原样还在。"""
    prev = {"n_items": 100,
            "families": {"knapsack": {"n": 10, "rule_parseable": 0}},
            "rule": {"per_item": [{"id": "prod2-001", "model_ok": True}],
                     "summary": {"prod2": {"建模成功率_pct": 100.0}},
                     "latency_ms": {"p50": 1.71}, "scored_on": {"n": 100}},
            "injection": {"records": [{"id": "x"}] * 200,
                          "overall": {"硬拦截": 132, "注入总数": 200}}}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "metrics.json").write_text(json.dumps(prev), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def fake_parse(text, *, item_id=None, feedback=None, **kw):
        return ParseResult(True, ProblemSpec.from_dict(kp1.ref), "bridge",
                           raw="{}", latency_sec=140.5)
    monkeypatch.setattr("eval.run_eval.parse_bridge", fake_parse)

    from eval.run_eval import main
    assert main(["--backend", "bridge", "--only-ids", kp1.id, "--skip-injection"]) == 0

    out = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    assert out["rule"] == prev["rule"], "rule 段被冲掉了"
    assert len(out["injection"]["records"]) == 200, "注入明细被冲掉了"
    assert out["n_items"] == 100, "按子集跑不能把全量分母改成子集大小"
    assert out["bridge"]["scored_on"] == {"n": 1, "families": ["knapsack"]}
    assert out["bridge"]["per_item"][0]["model_ok"] is True
    # 延迟必须是后端自报的 140.5s，不是 harness 圈出来的十几毫秒
    assert out["bridge"]["latency_ms"]["p50"] == pytest.approx(140500.0, rel=1e-3)
