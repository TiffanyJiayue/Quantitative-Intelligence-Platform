"""AI Research Copilot：可选 LLM 润色层。

原则（计划书 4.3 / 9.8）：AI 是 Copilot 而不是 Calculator。
- 配置来自 config.yaml 的 llm 段（或 QIP_LLM_* 环境变量）；默认 enabled=false，不访问任何服务。
- LLM 只能在给定的数字上做语言解释；返回后用 `numbers_consistent()` 校验——文本里出现的数字必须来自输入事实，否则回退到规则文本。
"""
from __future__ import annotations

import re
from typing import Optional

from ..llm import LLMClient, LLMError
from ..settings import LLMSettings, settings

SYSTEM_PROMPT = (
    "你是计量经济分析助手（Research Copilot）。你的任务是用清晰的语言解释已经计算好的统计结果。"
    "严格规则：1) 不得生成、修改或推算任何数字，只能引用给定事实中的数字；"
    "2) 不得把相关关系表述为因果关系，除非事实中标注了因果识别方法；"
    "3) 预测贡献（SHAP）不等于因果贡献，必须保持这一区分；"
    "4) 结论要给出解释边界与风险提示；5) 使用与用户相同的语言（{lang}）。"
)
LANG_NAMES = {"zh": "中文", "en": "English", "es": "Español"}


class CopilotConfig(LLMSettings):
    """兼容旧接口：CopilotConfig.from_env() 现在等价于读取 settings.llm。"""

    @classmethod
    def from_env(cls) -> "CopilotConfig":
        s = settings.reload().llm
        return cls(**s.__dict__)


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_numbers(text: str) -> set[str]:
    out = set()
    for m in _NUM_RE.findall(text):
        try:
            out.add(f"{float(m):.6g}")
        except ValueError:
            continue
    return out


def numbers_consistent(generated: str, facts: str, *, tolerance_extra: int = 0) -> bool:
    """生成文本中的数字必须是事实文本中出现过的数字（允许 tolerance_extra 个例外，默认 0）。"""
    allowed = extract_numbers(facts)
    extra = [n for n in extract_numbers(generated) if n not in allowed]
    return len(extra) <= tolerance_extra


class Copilot:
    """规则优先、LLM 可选的解释器。"""

    def __init__(self, config: Optional[LLMSettings] = None, client: Optional[LLMClient] = None):
        self.config = config or settings.llm
        self.client = client or LLMClient(self.config)
        self.last_error: Optional[str] = None
        self.last_mode: str = "rules"

    @property
    def enabled(self) -> bool:
        return self.client.enabled

    def explain(self, facts: str, fallback: str, *, instruction: str = "请基于以下事实写一段面向决策者的解释。", lang: str = "zh") -> str:
        """facts：由统计引擎产生的事实（含数字）；fallback：规则生成文本。LLM 失败或数字不一致时返回 fallback。"""
        self.last_mode = "rules"
        if not self.enabled:
            return fallback
        try:
            resp = self.client.chat([
                {"role": "system", "content": SYSTEM_PROMPT.format(lang=LANG_NAMES.get(lang, lang))},
                {"role": "user", "content": f"{instruction}\n\n事实：\n{facts}\n\n要求：只引用事实中的数字；不要新增数字；保持“相关≠因果”“预测贡献≠因果贡献”的区分。"},
            ])
            text = resp.content
        except LLMError as e:
            self.last_error = str(e)
            return fallback
        if not text or not numbers_consistent(text, facts):
            self.last_error = "LLM 输出包含事实之外的数字，已回退到规则文本"
            return fallback
        self.last_mode = "llm"
        return text.strip()
