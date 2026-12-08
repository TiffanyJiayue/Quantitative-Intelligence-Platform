"""统一结果结构 ModelResult（计划书第十八节）。

所有 analytics 函数返回 ModelResult；report / copilot 层只读不算。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

Level = Literal["green", "yellow", "red"]
LEVELS: tuple[str, ...] = ("green", "yellow", "red")
LEVEL_ORDER = {"green": 0, "yellow": 1, "red": 2}


@dataclass
class Warning:
    """诊断/风险提示。level 只能是 green / yellow / red（不给总分）。"""

    level: Level
    code: str
    message: str
    suggestion: str = ""
    value: Optional[float] = None

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"warning level must be one of {LEVELS}, got {self.level!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Warning":
        return cls(**d)


def worst_level(warnings: list[Warning]) -> Level:
    """返回一组警告中最严重的等级（无警告视为 green）。"""
    if not warnings:
        return "green"
    return max((w.level for w in warnings), key=lambda l: LEVEL_ORDER[l])  # type: ignore[return-value]


def _jsonable(obj: Any) -> Any:
    """把 numpy / pandas 对象转换为可 JSON 序列化的 Python 对象。"""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (int,)):
        return obj
    if isinstance(obj, Warning):
        return obj.to_dict()
    if isinstance(obj, pd.DataFrame):
        return {"__dataframe__": True, "data": json.loads(obj.to_json(orient="split", date_format="iso"))}
    if isinstance(obj, pd.Series):
        return {"__series__": True, "name": obj.name, "index": _jsonable(list(obj.index)), "values": _jsonable(list(obj.values))}
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, "to_dict"):
        return _jsonable(obj.to_dict())
    return str(obj)


def _unjsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__dataframe__"):
            d = obj["data"]
            return pd.DataFrame(d["data"], index=d["index"], columns=d["columns"])
        if obj.get("__series__"):
            return pd.Series(obj["values"], index=obj["index"], name=obj.get("name"))
        return {k: _unjsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unjsonable(v) for v in obj]
    return obj


@dataclass
class ModelResult:
    """统一模型结果。

    coefficients / standard_errors / confidence_intervals / pvalues 的键都是变量名（含 const）。
    diagnostics 由 Diagnostic Engine 填充；attribution / causal_effect 由对应 Studio 填充。
    metadata 固定包含 config、n_obs、data_version、random_state、libraries、timestamp。
    artifacts 保存内存对象（拟合对象、设计矩阵、残差），不序列化。
    """

    model: str
    coefficients: dict[str, float] = field(default_factory=dict)
    standard_errors: dict[str, float] = field(default_factory=dict)
    confidence_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    pvalues: dict[str, float] = field(default_factory=dict)
    fit_metrics: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    predictions: Optional[pd.Series] = None
    attribution: dict[str, Any] = field(default_factory=dict)
    causal_effect: dict[str, Any] = field(default_factory=dict)
    warnings: list[Warning] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------------ helpers
    @property
    def params(self) -> list[str]:
        return list(self.coefficients.keys())

    @property
    def risk_level(self) -> Level:
        return worst_level(self.warnings)

    def add_warning(self, level: Level, code: str, message: str, suggestion: str = "", value: Optional[float] = None) -> None:
        self.warnings.append(Warning(level=level, code=code, message=message, suggestion=suggestion, value=value))

    def coef_table(self) -> pd.DataFrame:
        """系数表：coef / se / t / p / ci_low / ci_high / stars。"""
        rows = []
        for k in self.coefficients:
            coef = self.coefficients[k]
            se = self.standard_errors.get(k, float("nan"))
            p = self.pvalues.get(k, float("nan"))
            ci = self.confidence_intervals.get(k, (float("nan"), float("nan")))
            t = coef / se if se and not math.isnan(se) and se != 0 else float("nan")
            rows.append({"variable": k, "coef": coef, "se": se, "t": t, "p": p, "ci_low": ci[0], "ci_high": ci[1], "stars": stars(p)})
        return pd.DataFrame(rows).set_index("variable")

    def significant(self, alpha: float = 0.05, exclude_const: bool = True) -> list[str]:
        out = [k for k, p in self.pvalues.items() if p is not None and not math.isnan(p) and p < alpha]
        if exclude_const:
            out = [k for k in out if k.lower() not in ("const", "intercept")]
        return out

    def summary(self) -> str:
        lines = [f"Model: {self.model}", f"n_obs: {self.metadata.get('n_obs')}", ""]
        if self.coefficients:
            lines.append(self.coef_table().round(4).to_string())
        if self.fit_metrics:
            lines.append("")
            lines.append("Fit: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in self.fit_metrics.items()))
        if self.causal_effect:
            lines.append("")
            lines.append("Causal effect: " + json.dumps(_jsonable(self.causal_effect), ensure_ascii=False))
        if self.warnings:
            lines.append("")
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  [{w.level.upper()}] {w.code}: {w.message}")
        return "\n".join(lines)

    # ------------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        d = {
            "model": self.model,
            "coefficients": _jsonable(self.coefficients),
            "standard_errors": _jsonable(self.standard_errors),
            "confidence_intervals": {k: [_jsonable(v[0]), _jsonable(v[1])] for k, v in self.confidence_intervals.items()},
            "pvalues": _jsonable(self.pvalues),
            "fit_metrics": _jsonable(self.fit_metrics),
            "diagnostics": _jsonable(self.diagnostics),
            "predictions": _jsonable(self.predictions) if self.predictions is not None else None,
            "attribution": _jsonable(self.attribution),
            "causal_effect": _jsonable(self.causal_effect),
            "warnings": [w.to_dict() for w in self.warnings],
            "metadata": _jsonable(self.metadata),
        }
        return d

    def to_json(self, **kw: Any) -> str:
        kw.setdefault("ensure_ascii", False)
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelResult":
        preds = d.get("predictions")
        return cls(
            model=d["model"],
            coefficients=dict(d.get("coefficients", {})),
            standard_errors=dict(d.get("standard_errors", {})),
            confidence_intervals={k: (v[0], v[1]) for k, v in d.get("confidence_intervals", {}).items()},
            pvalues=dict(d.get("pvalues", {})),
            fit_metrics=dict(d.get("fit_metrics", {})),
            diagnostics=_unjsonable(d.get("diagnostics", {})),
            predictions=_unjsonable(preds) if preds is not None else None,
            attribution=_unjsonable(d.get("attribution", {})),
            causal_effect=_unjsonable(d.get("causal_effect", {})),
            warnings=[Warning.from_dict(w) for w in d.get("warnings", [])],
            metadata=_unjsonable(d.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, s: str) -> "ModelResult":
        return cls.from_dict(json.loads(s))


def stars(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.1:
        return "*"
    return ""
