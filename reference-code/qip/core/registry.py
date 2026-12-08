"""模型注册表与统一入口 run_model(config, df)。"""
from __future__ import annotations

import hashlib
import importlib
import platform
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from .config import ModelConfig
from .errors import DataError, ModelError
from .result import ModelResult

ModelFn = Callable[[pd.DataFrame, ModelConfig], ModelResult]

_REGISTRY: dict[str, dict[str, Any]] = {}

# 懒加载：首次 run_model 时导入所有 studio 模块以触发 @register。
_STUDIO_MODULES = (
    "qip.regression.ols",
    "qip.regression.regularized",
    "qip.panel.models",
    "qip.panel.mundlak",
    "qip.ml.xgb",
    "qip.causal.did",
    "qip.causal.event_study",
    "qip.causal.matching",
    "qip.causal.synth",
)
_LOADED = False


def register(name: str, *, studio: str = "", description: str = "", panel: bool = False) -> Callable[[ModelFn], ModelFn]:
    """把 fit 函数注册到注册表。"""

    def deco(fn: ModelFn) -> ModelFn:
        _REGISTRY[name] = {"fn": fn, "studio": studio, "description": description, "panel": panel}
        return fn

    return deco


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    for m in _STUDIO_MODULES:
        try:
            importlib.import_module(m)
        except ImportError as e:  # 模块缺失不应阻塞其他模型
            _REGISTRY.setdefault("__import_errors__", {"fn": None, "studio": "", "description": "", "panel": False, "errors": []})
            _REGISTRY["__import_errors__"]["errors"].append(f"{m}: {e}")  # type: ignore[index]
    _LOADED = True


def list_models() -> pd.DataFrame:
    _ensure_loaded()
    rows = [{"model": k, "studio": v["studio"], "panel": v["panel"], "description": v["description"]} for k, v in _REGISTRY.items() if not k.startswith("__")]
    return pd.DataFrame(rows).sort_values(["studio", "model"]).reset_index(drop=True)


def get_model(name: str) -> ModelFn:
    _ensure_loaded()
    if name not in _REGISTRY or _REGISTRY[name]["fn"] is None:
        avail = ", ".join(sorted(k for k in _REGISTRY if not k.startswith("__")))
        raise ModelError(f"未注册的模型 {name!r}。可用模型：{avail}")
    return _REGISTRY[name]["fn"]


# ----------------------------------------------------------------------------- data helpers

def data_hash(df: pd.DataFrame) -> str:
    """数据内容哈希（列名 + 值），用于数据版本。"""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:16]


def library_versions() -> dict[str, str]:
    out: dict[str, str] = {"python": platform.python_version()}
    for lib in ("numpy", "pandas", "scipy", "statsmodels", "linearmodels", "sklearn", "xgboost", "shap"):
        try:
            out[lib] = importlib.import_module(lib).__version__
        except Exception:
            out[lib] = "n/a"
    return out


def validate_columns(df: pd.DataFrame, config: ModelConfig, extra: Optional[list[str]] = None) -> None:
    need = [config.y, *config.x]
    if config.entity:
        need.append(config.entity)
    if config.time:
        need.append(config.time)
    need += extra or []
    missing = [c for c in need if c and c not in df.columns]
    if missing:
        raise DataError(f"数据缺少列：{missing}")


def prepare_design(df: pd.DataFrame, config: ModelConfig, *, add_const: bool = True, dropna: bool = True) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """返回 (y, X, used_df)。X 可含 const。used_df 是去缺失后的原始子集（含 entity/time）。"""
    validate_columns(df, config)
    cols = [config.y, *config.x]
    keep = [c for c in (config.entity, config.time) if c]
    sub = df[cols + keep].copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    all_nan = [c for c in config.x if sub[c].isna().all()]
    if all_nan:
        raise DataError(f"解释变量全部缺失：{all_nan}")
    if dropna:
        sub = sub.dropna(subset=cols)
    if len(sub) == 0:
        raise DataError("去缺失后没有可用样本")
    if len(sub) <= len(config.x) + 1:
        raise ModelError(f"样本量 {len(sub)} 不足以估计 {len(config.x)} 个参数")
    y = sub[config.y].astype(float)
    X = sub[config.x].astype(float)
    if add_const:
        X.insert(0, "const", 1.0)
    return y, X, sub


def base_metadata(df_used: pd.DataFrame, config: ModelConfig, df_full: Optional[pd.DataFrame] = None, **extra: Any) -> dict[str, Any]:
    md: dict[str, Any] = {
        "config": config.to_dict(),
        "n_obs": int(len(df_used)),
        "data_version": data_hash(df_full if df_full is not None else df_used),
        "sample_index": [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in df_used.index[:5000]],
        "random_state": config.random_state,
        "libraries": library_versions(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if config.entity and config.entity in df_used.columns:
        md["n_entities"] = int(df_used[config.entity].nunique())
    if config.time and config.time in df_used.columns:
        md["time_range"] = [str(df_used[config.time].min()), str(df_used[config.time].max())]
    md.update(extra)
    return md


def run_model(config: ModelConfig | dict[str, Any], df: pd.DataFrame) -> ModelResult:
    """统一入口：result = run_model(config, dataframe)。"""
    if isinstance(config, dict):
        config = ModelConfig.from_dict(config)
    if not isinstance(df, pd.DataFrame):
        raise DataError("df 必须是 pandas.DataFrame")
    fn = get_model(config.model)
    t0 = time.perf_counter()
    result = fn(df, config)
    if not isinstance(result, ModelResult):
        raise ModelError(f"模型 {config.model} 未返回 ModelResult")
    result.metadata.setdefault("config", config.to_dict())
    result.metadata.setdefault("data_version", data_hash(df))
    result.metadata.setdefault("libraries", library_versions())
    result.metadata["runtime_seconds"] = round(time.perf_counter() - t0, 4)
    return result
