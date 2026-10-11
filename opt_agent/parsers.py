"""①解析层：自然语言 -> ProblemSpec，双后端。

## 为什么要两个后端

主手册 3.3 说"LLM 解析"，但本机没有任何可编程 LLM 端点（无 API key、无本地推理服务）。
两条路：A 为了跑项目去借付费 API（违背零成本原则）；B 把项目主干押在脆弱的桌面客户端桥
上（客户端一升级就崩，简历项目扛不住）。

所以做成**后端无关的解析契约 + 两个实现**：
  * `rule` —— 确定性中文文法解析器。**零依赖、可复现、免费**，作为对照基线；
  * `llm`  —— OpenAI 兼容适配器，base_url / key / model 走环境变量，接任一云端点即用。

这样做的三个好处（面试可直接讲）：
  1. 评测集能当天跑通出真指标，不必等算力；
  2. `llm` vs `rule` 天然形成**对照数据** —— "LLM 相比规则基线强在哪、错在哪"
     正是校验层存在的理由，也是这项目跟套壳 Demo 的区别；
  3. 解析后端与校验层解耦：校验层（④⑤）对两个后端一视同仁，代码一行不改。

## 诚实边界

`rule` 后端是模板文法，评测集按该文法的句式族构造，因此 rule 在同分布题上分数偏高是
**构造性事实**，不是能力上限。跨句式/口语化题 rule 会失败 —— 评测集里专门留了 held-out
难题族来暴露这一点，指标报告分开呈现，不混在一起自夸。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .schema import ProblemSpec


@dataclass
class ParseResult:
    """解析层统一产物。失败也返回结构化原因，供 ReAct 层决定回修策略。"""

    ok: bool
    spec: ProblemSpec | None
    backend: str
    error: str = ""
    raw: str = ""
    tokens_used: int = 0
    latency_sec: float = 0.0


# ============================================================ 后端 B：LLM
LLM_SYSTEM_PROMPT = """你是运筹建模引擎。把用户的中文优化问题翻译成严格的 JSON 数学规划模型。

只输出 JSON，不要解释、不要 markdown 代码围栏。字段定义：
{
  "name": "模型名",
  "sense": "maximize" | "minimize",
  "variables": [{"name":"标识符","type":"continuous|integer|binary","lower":数字或null,"upper":数字或null,"description":"含义"}],
  "objective": {"变量名": 系数},
  "constraints": [{"name":"约束名","coefficients":{"变量名":系数},"sense":"<=|>=|==","rhs":数字,"description":"含义"}],
  "notes": "关键建模假设"
}

硬性要求（违反会被下游校验层拒收并退回给你重写）：
1. 所有数字必须逐字来自题目原文。禁止换算、禁止估算、禁止编造。
2. 题目说"共/现有/不超过/最多"的资源 -> "<="；"至少/不少于/必须满足" -> ">="。
3. 产量、件数、人数、车辆数这类离散计数 -> type 必须是 integer（题目允许分数时才用 continuous）。
4. 每个决策变量默认非负：lower 写 0，不要留 null，除非题目明确允许负值。
5. 每一条资源/需求/比例限制都必须变成一个约束，一条都不许漏。
6. coefficients 里只能引用 variables 里声明过的变量名。"""


def parse_llm(text: str, *, model: str | None = None, base_url: str | None = None,
              api_key: str | None = None, timeout: int = 60,
              feedback: list[str] | None = None) -> ParseResult:
    """OpenAI 兼容 /chat/completions 调用。未配置端点时明确报"不可用"，不假装成功。

    feedback：ReAct 自修正环把上一轮校验层/忠实性层的具体意见带回来。
    带上之后 prompt 明确只要求"改这几处、其余不动"——不加这句约束，
    模型会顺手把本来正确的部分也重写一遍（实测这类"越修越坏"是 ReAct 环的主要风险）。
    """
    import time
    base = (base_url or os.environ.get("OPT_LLM_BASE_URL", "")).rstrip("/")
    key = api_key or os.environ.get("OPT_LLM_API_KEY", "")
    mdl = model or os.environ.get("OPT_LLM_MODEL", "")
    if not base or not mdl:
        return ParseResult(False, None, "llm",
                           error="LLM 后端未配置（需环境变量 OPT_LLM_BASE_URL / OPT_LLM_MODEL / OPT_LLM_API_KEY）")
    if "responses" in base or base.endswith("/v1"):
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    else:
        url = f"{base}/v1/chat/completions"
    user = text
    if feedback:
        user += ("\n\n上一次建模被校验层拦下，具体问题如下。只修这些问题，"
                 "与问题无关的变量、系数、约束一律保持原样：\n- " + "\n- ".join(feedback))
    body = {
        "model": mdl,
        "messages": [{"role": "system", "content": LLM_SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - 端点由用户显式配置
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return ParseResult(False, None, "llm", error=f"{type(exc).__name__}: {exc}",
                           latency_sec=time.perf_counter() - t0)
    content = payload["choices"][0]["message"]["content"]
    usage = int(payload.get("usage", {}).get("total_tokens", 0))
    spec, err = _spec_from_json_text(content)
    return ParseResult(spec is not None, spec, "llm", error=err, raw=content, tokens_used=usage,
                       latency_sec=time.perf_counter() - t0)


def _spec_from_json_text(content: str) -> tuple[ProblemSpec | None, str]:
    """从模型回复里抠出 JSON（容忍 ```json 围栏与前后废话），再交给 schema 做结构校验。"""
    s = content.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"```$", "", s).strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None, "回复中找不到 JSON 对象"
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return None, f"JSON 解析失败: {exc}"
    try:
        return ProblemSpec.from_dict(data), ""
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"结构校验失败: {exc}"
