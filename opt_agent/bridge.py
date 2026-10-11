r"""①解析层后端 C：本机桌面客户端桥（千问办公 · 标准档）。

## 为什么需要第三个后端

`llm` 后端走 OpenAI 兼容 HTTP，前提是有一个能连的端点。本机**没有任何**这样的端点
（无 API key、无本地推理服务），于是 `llm` 后端的代码写完了却一次都没跑过分 ——
而项目标题里写着"LLM 驱动"。这条空档不能靠嘴补，只能补一次真实跑分。

本机唯一可免费编程调用的算力，是 `D:\dsh\桌面AI客户端桥` 那个 CDP 桥
（驱动桌面客户端的登录态额度）。所以加后端 C，把这条真实跑分补上。

## 与 `llm` 后端共用同一份契约

prompt 用 `parsers.LLM_SYSTEM_PROMPT` 原文，回复走 `parsers._spec_from_json_text`
同一个解析/结构校验函数。这样 bridge 与 llm 的差别**只有传输**，
分数差别就能归因到模型本身，而不是归因到两套 prompt。

## 三条来自桥侧的硬约束（不是本机代码的怪癖，是它的既有踩坑记录）

1. **prompt 必须是单行**。多行字符串注入后编辑器 innerText 与原文不一致，
   桥的回读比对会报"注入未生效"。所以这里把 system prompt 压成一行（`_one_line`）。
2. **每题都要点"新任务"**。CDP 每次 ask 落在**当前会话**里，不点新任务，
   上一题的题目和答案会留在上下文里 —— 模型会照着上一题抄结构，
   30 题就不再是 30 次独立解析，指标立刻失真。
3. **取回复正文只能读 DOM**。`ask` 的 stdout 是界面 chroming；
   正文在 `[class*="markdown"]` 元素里，取最后一个。

## 额度与可复现

标准档 <1 积分/次（日抛 100 积分），30 题远在预算内。每次调用的**原始回复全文**
落盘到 `results/bridge_raw/<item_id>.json`：
一是撞额度/桥坏时进度不丢（无状态通道必须每步落盘），
二是简历上那个数字能反查到模型当时到底吐了什么，而不是只有一句"我测过"。
重跑时命中缓存就直接读文件，**不再烧第二次额度**。
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .parsers import LLM_SYSTEM_PROMPT, ParseResult, _spec_from_json_text

#: 桥目录（可用环境变量 OPT_BRIDGE_DIR 覆盖，换机器不用改代码）
BRIDGE_DIR = Path(os.environ.get("OPT_BRIDGE_DIR", r"D:\dsh\桌面AI客户端桥\工具"))
APP = os.environ.get("OPT_BRIDGE_APP", "qwen")
#: 侧栏"新任务"按钮中心坐标（实测：BUTTON 文本"新任务" @126,106）
NEW_TASK_XY = (126.0, 106.0)
_ANSWER_JS = ("(() => { const els = [...document.querySelectorAll('[class*=\"markdown\"]')]"
              ".map(e => (e.innerText || '').trim()).filter(Boolean);"
              "return JSON.stringify(els.slice(-8)); })()")


def _one_line(s: str) -> str:
    """压成单行：桥对多行注入的回读比对会失败（见模块顶注 1）。"""
    return re.sub(r"\s+", " ", s).strip()


def build_prompt(text: str, feedback: list[str] | None = None) -> str:
    """与 parse_llm 等价的信息量：同一份 system prompt + 题干 + ReAct 反馈。"""
    p = f"{_one_line(LLM_SYSTEM_PROMPT)} 题目：{_one_line(text)} 只输出JSON。"
    if feedback:
        p += (" 上一次建模被校验层拦下，具体问题如下。只修这些问题，"
              "与问题无关的变量、系数、约束一律保持原样： " + "；".join(feedback))
    return p


def _client() -> Any:
    if str(BRIDGE_DIR) not in sys.path:
        sys.path.insert(0, str(BRIDGE_DIR))
    import cdp_client  # noqa: PLC0415 - 延迟导入：只有用桥后端时才依赖它
    return cdp_client


#: 客户端**正在进行**的标记。注意不收"深度思考" —— 那是思考区的常驻折叠头，
#: 答完了也还在页面上，拿它当标记会把每一发都拖到超时。
_THINK_MARKERS = ("正在思考", "思考中", "生成中")


def _harvest(cc) -> tuple[list[str], str]:
    """读 markdown 块 + 整页文本（后者用来看"还在想"的标记）。"""
    cdp, _ = cc.connect_app(APP)
    try:
        blocks = json.loads(cc.js(cdp, _ANSWER_JS) or "[]")
        body = str(cc.js(cdp, "document.body.innerText") or "")
    finally:
        cdp.close()
    return blocks, body


def ask(prompt: str, *, wait: float = 150.0, poll: float = 3.0,
        new_task: bool = True, extra_wait: float = 90.0) -> tuple[int, str, str]:
    """一发：点新任务 → 注入并发送 → 读 DOM 取正文。返回 (桥返回码, 正文, 桥日志)。

    cmd_ask 的完成判据是"document.body.innerText 长度连续几轮不变"，
    而**思考阶段正文不新增字符、长度也是不变的** —— 实测 kp-003 就是这么栽的：
    页面停在「正在思考… 22.8s」时桥判定"答完了"，我抓到一个空 markdown 块，
    于是把一次基础设施竞态记成了模型失分。
    所以这里再补一轮判据：正文非空 + 页面上没有进行中标记 + 看起来是完整的 JSON
    （以 } 收尾）才算拿到；拿不到就继续等到 extra_wait。
    """
    cc = _client()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        if new_task:
            cc.cmd_clickxy(APP, *NEW_TASK_XY)
            time.sleep(1.5)
        rc = cc.cmd_ask(APP, prompt, wait=wait, poll=poll)
        answer = ""
        deadline = time.time() + extra_wait
        while True:
            try:
                blocks, body = _harvest(cc)
                answer = blocks[-1] if blocks else ""
            except Exception as exc:  # 桥断了也要把这一发的状态带回去，不能抛
                log.write(f"\n[answer-read failed] {type(exc).__name__}: {exc}\n")
                answer = ""
                break
            busy = any(m in body for m in _THINK_MARKERS)
            tail = answer.rstrip()
            complete = bool(tail) and tail.endswith("}") and "{" in tail
            if not busy and (complete or time.time() >= deadline):
                break
            if time.time() >= deadline:
                log.write(f"\n[harvest timeout] busy={busy} len={len(answer)} "
                          f"tail={tail[-40:]!r}\n")
                break
            time.sleep(poll)
    return rc, answer, log.getvalue()


def parse_bridge(text: str, *, item_id: str | None = None, feedback: list[str] | None = None,
                 cache_dir: str | Path | None = "results/bridge_raw",
                 wait: float = 150.0, retry: int = 1) -> ParseResult:
    """桌面客户端桥后端。item_id 给了就落盘/复用缓存。"""
    t0 = time.perf_counter()
    cpath = Path(cache_dir) / f"{item_id}.json" if (cache_dir and item_id) else None
    prompt = build_prompt(text, feedback)
    if cpath is not None and cpath.exists() and not feedback:
        rec = json.loads(cpath.read_text(encoding="utf-8"))
        rc, answer = int(rec.get("rc", 0)), str(rec.get("answer", ""))
        if answer:
            spec, err = _spec_from_json_text(answer)
            return ParseResult(spec is not None, spec, "bridge", error=err, raw=answer,
                               latency_sec=float(rec.get("latency_sec", 0.0)) or
                                              (time.perf_counter() - t0))
    rc, answer, clog = ask(prompt, wait=wait)
    if not answer and retry > 0:                     # 只补一发：重试烧的是额度
        rc, answer, clog = ask(prompt, wait=wait)
    spec, err = _spec_from_json_text(answer) if answer else (None, f"桥未返回正文（rc={rc}）")
    lat = time.perf_counter() - t0
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps({"id": item_id, "app": APP, "rc": rc, "ok": spec is not None,
                                     "prompt": prompt, "answer": answer, "bridge_log": clog,
                                     "latency_sec": round(lat, 3),
                                     "ts": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    return ParseResult(spec is not None, spec, "bridge", error=err, raw=answer, latency_sec=lat)
