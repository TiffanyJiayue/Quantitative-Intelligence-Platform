"""OLS 回归（Econometrics Studio）。

提供：
- ``fit_ols``：经典 OLS，支持 nonrobust / HC1 / HC3 / clustered（按实体聚类）标准误；
- ``fit_ols_standardized``：标准化（beta）回归，y 与 x 在使用样本内 z-score 后再做 OLS；
- ``ols_from_arrays``：底层 helper，供其他模块（panel / diagnostics / scenario）复用。

所有结果写入 ModelResult 并遵守 docs/superpowers/contract.md 的 artifacts 契约。
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper

from ..core import ModelConfig, ModelError, ModelResult, base_metadata, prepare_design, register

COV_TYPES: tuple[str, ...] = ("nonrobust", "HC1", "HC3", "clustered")

# 诊断阈值
_MIN_OBS_PER_PARAM = 10        # 每个参数至少 10 个观测，否则 yellow
_COND_NUMBER_THRESHOLD = 1000.0  # 条件数超过该值提示多重共线性


def ols_from_arrays(
    y: pd.Series | np.ndarray,
    X: pd.DataFrame | np.ndarray,
    cov: str = "nonrobust",
    groups: Optional[pd.Series | np.ndarray] = None,
) -> RegressionResultsWrapper:
    """用 statsmodels 拟合 OLS 并返回结果对象。

    参数
    ----
    y, X : 因变量与设计矩阵（X 应已含 const 列，如需要）。
    cov  : "nonrobust" | "HC1" | "HC3" | "clustered"。
    groups : cov="clustered" 时的聚类分组变量（与 y 等长）。

    说明
    ----
    - clustered 使用 statsmodels 的 ``cov_type="cluster"``，默认带有限样本修正
      （``use_correction=True``），与 Stata 的 ``vce(cluster)`` 一致。
    - 不吞异常：奇异矩阵等数值问题以 ModelError 抛出。
    """
    if cov not in COV_TYPES:
        raise ModelError(f"不支持的标准误类型 cov={cov!r}，可选：{COV_TYPES}")
    model = sm.OLS(np.asarray(y, dtype=float), np.asarray(X, dtype=float) if not isinstance(X, pd.DataFrame) else X)
    try:
        if cov == "nonrobust":
            res = model.fit()
        elif cov == "clustered":
            if groups is None:
                raise ModelError("cov='clustered' 需要提供 groups（聚类变量）")
            codes = pd.factorize(pd.Series(np.asarray(groups)))[0]
            res = model.fit(cov_type="cluster", cov_kwds={"groups": codes})
        else:
            res = model.fit(cov_type=cov)
    except np.linalg.LinAlgError as e:  # pragma: no cover - 理论上 pinv 不会抛，保险
        raise ModelError(f"OLS 估计失败（线性代数错误）：{e}") from e
    return res


def _fill_from_statsmodels(result: ModelResult, res: RegressionResultsWrapper, names: list[str], alpha: float) -> None:
    """把 statsmodels 结果对象的系数 / 标准误 / 置信区间 / p 值写入 ModelResult。"""
    params = np.asarray(res.params, dtype=float)
    bse = np.asarray(res.bse, dtype=float)
    pvals = np.asarray(res.pvalues, dtype=float)
    ci = np.asarray(res.conf_int(alpha=alpha), dtype=float)
    result.coefficients = {k: float(v) for k, v in zip(names, params)}
    result.standard_errors = {k: float(v) for k, v in zip(names, bse)}
    result.pvalues = {k: float(v) for k, v in zip(names, pvals)}
    result.confidence_intervals = {k: (float(lo), float(hi)) for k, (lo, hi) in zip(names, ci)}


def _fit_metrics(res: RegressionResultsWrapper, resid: np.ndarray) -> dict[str, float]:
    """统一的 OLS 拟合指标键名。"""
    n = int(res.nobs)
    return {
        "r2": float(res.rsquared),
        "r2_adj": float(res.rsquared_adj),
        "n_obs": n,
        "aic": float(res.aic),
        "bic": float(res.bic),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "f_stat": float(res.fvalue) if res.fvalue is not None and np.isfinite(res.fvalue) else float("nan"),
        "f_pvalue": float(res.f_pvalue) if res.f_pvalue is not None and np.isfinite(res.f_pvalue) else float("nan"),
    }


def _design_warnings(result: ModelResult, X: pd.DataFrame, n_obs: int) -> None:
    """设计矩阵相关的警告：样本/参数比、秩亏、条件数。"""
    n_params = X.shape[1]
    ratio = n_obs / max(n_params, 1)
    if ratio < _MIN_OBS_PER_PARAM:
        result.add_warning(
            "yellow", "LOW_OBS_PER_PARAM",
            f"每个参数仅有 {ratio:.1f} 个观测（n_obs={n_obs}, n_params={n_params}），估计不稳定",
            suggestion="减少解释变量或增加样本", value=float(ratio),
        )
    Xv = X.to_numpy(dtype=float)
    rank = int(np.linalg.matrix_rank(Xv))
    if rank < n_params:
        result.add_warning(
            "red", "RANK_DEFICIENT",
            f"设计矩阵秩亏：rank={rank} < 参数数 {n_params}，存在完全共线的变量，系数不可识别",
            suggestion="删除完全共线的变量（如 trade = exports + imports）", value=float(rank),
        )
    # 条件数：对各列按欧氏范数缩放后计算，避免量纲差异导致虚假的大条件数
    norms = np.linalg.norm(Xv, axis=0)
    norms[norms == 0] = 1.0
    cond = float(np.linalg.cond(Xv / norms))
    result.metadata["condition_number"] = cond
    if cond > _COND_NUMBER_THRESHOLD:
        result.add_warning(
            "yellow", "HIGH_CONDITION_NUMBER",
            f"设计矩阵条件数 {cond:.1f} > {_COND_NUMBER_THRESHOLD:.0f}，可能存在多重共线性",
            suggestion="检查 VIF，考虑删除高度相关的变量或使用岭回归", value=cond,
        )


def _resolve_groups(config: ModelConfig, used_df: pd.DataFrame, cov: str) -> Optional[pd.Series]:
    if cov != "clustered":
        return None
    if not config.entity:
        raise ModelError("cov='clustered' 需要在 ModelConfig 中指定 entity（聚类变量）")
    return used_df[config.entity]


def _build_result(
    model_name: str,
    df: pd.DataFrame,
    config: ModelConfig,
    y: pd.Series,
    X: pd.DataFrame,
    used_df: pd.DataFrame,
    *,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> ModelResult:
    """公共流程：拟合、填充系数、指标、artifacts、警告。"""
    cov = str(config.opt("cov", "nonrobust"))
    alpha = float(config.opt("alpha", 0.05))
    groups = _resolve_groups(config, used_df, cov)

    res = ols_from_arrays(y, X, cov=cov, groups=groups)
    names = list(X.columns)

    result = ModelResult(model=model_name)
    _fill_from_statsmodels(result, res, names, alpha)

    fitted = pd.Series(np.asarray(res.fittedvalues, dtype=float), index=y.index, name="fitted")
    resid = pd.Series(np.asarray(res.resid, dtype=float), index=y.index, name="resid")
    result.fit_metrics = _fit_metrics(res, resid.to_numpy())
    result.predictions = fitted

    cov_params = pd.DataFrame(np.asarray(res.cov_params(), dtype=float), index=names, columns=names)
    result.artifacts = {
        "y": y,
        "X": X,
        "resid": resid,
        "fitted": fitted,
        "cov_params": cov_params,
        "used_df": used_df,
        "fitted_model": res,
    }
    md_extra: dict[str, Any] = {"cov_type": cov, "alpha": alpha}
    if extra_metadata:
        md_extra.update(extra_metadata)
    result.metadata = base_metadata(used_df, config, df_full=df, **md_extra)
    if groups is not None:
        n_clusters = int(pd.Series(groups).nunique())
        result.metadata["n_clusters"] = n_clusters
        if n_clusters < 20:
            result.add_warning(
                "yellow", "FEW_CLUSTERS",
                f"聚类数仅 {n_clusters} 个（< 20），聚类标准误的渐近近似不可靠",
                suggestion="考虑 wild cluster bootstrap 或报告多种标准误", value=float(n_clusters),
            )
    _design_warnings(result, X, int(len(y)))
    return result


@register("ols", studio="econometrics", description="OLS（经典 / HC1 / HC3 / 按实体聚类标准误）")
def fit_ols(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """经典 OLS。

    options
    -------
    cov   : "nonrobust"（默认）| "HC1" | "HC3" | "clustered"（需 config.entity）。
    alpha : 置信区间显著性水平，默认 0.05（95% CI）。

    警告
    ----
    - LOW_OBS_PER_PARAM（yellow）：n_obs / n_params < 10；
    - RANK_DEFICIENT（red）：设计矩阵秩亏；
    - HIGH_CONDITION_NUMBER（yellow）：条件数 > 1000（值写入 metadata["condition_number"]）；
    - FEW_CLUSTERS（yellow）：聚类数 < 20。
    """
    y, X, used_df = prepare_design(df, config, add_const=True)
    return _build_result("ols", df, config, y, X, used_df)


@register("ols_standardized", studio="econometrics", description="标准化（beta）回归：y 与 x 在样本内 z-score 后做 OLS")
def fit_ols_standardized(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """标准化回归（beta coefficients）。

    y 与各 x 在使用样本内做 z-score（除以样本标准差 ddof=1），再做 OLS。
    标准化系数 = 原始系数 × sd(x) / sd(y)，可直接比较各变量的相对重要性。
    报告的 coefficients 不含 const（标准化后截距恒为 0）。

    metadata
    --------
    standardized=True；scales={变量: 原始标准差}（含 y），用于还原到原始量纲。
    """
    y_raw, X_raw, used_df = prepare_design(df, config, add_const=False)
    scales: dict[str, float] = {config.y: float(y_raw.std(ddof=1))}
    for c in X_raw.columns:
        scales[c] = float(X_raw[c].std(ddof=1))
    zero_sd = [k for k, v in scales.items() if not np.isfinite(v) or v == 0.0]
    if zero_sd:
        raise ModelError(f"以下变量在样本内方差为 0，无法标准化：{zero_sd}")
    y = ((y_raw - y_raw.mean()) / scales[config.y]).rename(config.y)
    X = (X_raw - X_raw.mean()) / pd.Series({c: scales[c] for c in X_raw.columns})
    # 标准化后截距为 0，不纳入设计矩阵
    result = _build_result(
        "ols_standardized", df, config, y, X, used_df,
        extra_metadata={"standardized": True, "scales": scales, "means": {config.y: float(y_raw.mean()), **{c: float(X_raw[c].mean()) for c in X_raw.columns}}},
    )
    # 标准化回归不包含 const：AIC/BIC 与 F 统计量基于无截距模型；r2 使用 centered 定义
    # （statsmodels 对无截距模型默认用 uncentered R²，而 z-score 后两者相等，因为 y 均值为 0）
    return result


__all__ = ["fit_ols", "fit_ols_standardized", "ols_from_arrays", "COV_TYPES"]
