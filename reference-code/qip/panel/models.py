"""面板数据模型（linearmodels）：Pooled OLS / 固定效应 FE / 双向固定效应 TWFE / 随机效应 RE / Hausman。

数据先用 ``qip.data.schema.to_panel_index`` 转为 MultiIndex(entity, time)，拟合后把残差 / 拟合值
映射回 ``used_df`` 的原始索引，使 artifacts 与 OLS 模型保持同样的对齐方式。

artifacts 契约（见 docs/superpowers/contract.md）：
- ``X`` 是去均值前的原始设计矩阵，始终含 const 列（即使 FE 的 coefficients 不含 const）；
- ``fitted`` 对 FE/TWFE 包含估计出的固定效应，使 ``y = fitted + resid`` 成立；
  仅 Xβ 的部分可由 ``fitted_model.fitted_values`` 取得。
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects
from linearmodels.panel.utility import AbsorbingEffectError

from ..core import DataError, ModelConfig, ModelError, ModelResult, base_metadata, prepare_design, register
from ..data.schema import to_panel_index

PANEL_COV_TYPES: tuple[str, ...] = ("clustered", "robust", "unadjusted", "driscoll_kraay", "clustered_twoway")
_ORIG_INDEX = "__orig_index__"
_MIN_PERIODS = 3
_MIN_CLUSTERS = 20


# ----------------------------------------------------------------------------- helpers

def _require_panel(config: ModelConfig) -> None:
    if not config.is_panel():
        raise DataError(f"面板模型需要同时指定 entity 与 time（当前 entity={config.entity!r}, time={config.time!r}）")


def _panel_frame(used_df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """把 used_df 转成 MultiIndex(entity, time)，并保留原始索引以便映射回去。"""
    dup = used_df.duplicated(subset=[config.entity, config.time])
    if dup.any():
        raise DataError(f"面板 (entity, time) 组合重复 {int(dup.sum())} 行，无法构造面板索引")
    pdf = to_panel_index(used_df.assign(**{_ORIG_INDEX: used_df.index}), config.entity, config.time)  # type: ignore[arg-type]
    return pdf


def _back_to_original(values: pd.Series | pd.DataFrame, pdf: pd.DataFrame, used_df: pd.DataFrame, name: str) -> pd.Series:
    """把 MultiIndex 对齐的向量映射回 used_df 的原始索引。"""
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    s = pd.Series(np.asarray(values, dtype=float), index=pdf.loc[values.index, _ORIG_INDEX].to_numpy(), name=name)
    return s.reindex(used_df.index)


def _resolve_cov(config: ModelConfig, default: str) -> tuple[str, dict[str, Any]]:
    cov = str(config.opt("cov", default))
    if cov not in PANEL_COV_TYPES:
        raise ModelError(f"不支持的面板标准误类型 cov={cov!r}，可选：{PANEL_COV_TYPES}")
    if cov == "clustered":
        return cov, {"cov_type": "clustered", "cluster_entity": True}
    if cov == "clustered_twoway":
        return cov, {"cov_type": "clustered", "cluster_entity": True, "cluster_time": True}
    if cov == "driscoll_kraay":  # 横截面相关 + 序列相关 + 异方差 稳健（linearmodels: kernel/Bartlett）
        kw = {"cov_type": "kernel", "kernel": "bartlett"}
        bw = config.opt("bandwidth")
        if bw is not None:
            kw["bandwidth"] = int(bw)
        return cov, kw
    if cov == "robust":
        return cov, {"cov_type": "robust"}
    return cov, {"cov_type": "unadjusted"}


def _twoway_demean(s: pd.Series, max_iter: int = 200, tol: float = 1e-12) -> pd.Series:
    """对 MultiIndex(entity, time) 的序列做实体 + 时间双向去均值（交替投影；平衡面板一次收敛）。"""
    out = s.astype(float).copy()
    for _ in range(max_iter):
        prev = out.copy()
        out = out - out.groupby(level=0).transform("mean")
        out = out - out.groupby(level=1).transform("mean")
        if float((out - prev).abs().max()) < tol:
            break
    return out


def _time_invariant(X: pd.DataFrame, groups: pd.Series) -> list[str]:
    """在所有实体内都不随时间变化的变量（会被实体效应完全吸收）。"""
    within_sd = X.groupby(groups.to_numpy()).std(ddof=0)
    return [c for c in X.columns if np.nanmax(within_sd[c].to_numpy()) == 0.0]


def _fill_from_linearmodels(result: ModelResult, res: Any, alpha: float) -> None:
    names = list(res.params.index)
    ci = res.conf_int(level=1 - alpha)
    result.coefficients = {k: float(res.params[k]) for k in names}
    result.standard_errors = {k: float(res.std_errors[k]) for k in names}
    result.pvalues = {k: float(res.pvalues[k]) for k in names}
    result.confidence_intervals = {k: (float(ci.loc[k, "lower"]), float(ci.loc[k, "upper"])) for k in names}


def _fit_panel(
    df: pd.DataFrame,
    config: ModelConfig,
    *,
    model_name: str,
    kind: str,
    entity_effects: bool,
    time_effects: bool,
    default_cov: str = "clustered",
) -> ModelResult:
    """Pooled / FE / TWFE / RE 公共流程。kind ∈ {"pooled","fe","re"}。"""
    _require_panel(config)
    y, X, used_df = prepare_design(df, config, add_const=True)
    alpha = float(config.opt("alpha", 0.05))
    cov, cov_kw = _resolve_cov(config, default_cov)
    pdf = _panel_frame(used_df, config)

    y_p = pdf[config.y].astype(float)
    include_const = kind in ("pooled", "re")
    exog_cols = (["const"] if include_const else []) + list(config.x)
    X_full = pdf[list(config.x)].astype(float)
    X_full.insert(0, "const", 1.0)
    exog = X_full[exog_cols]

    result = ModelResult(model=model_name)
    if entity_effects:
        invariant = _time_invariant(X[config.x], used_df[config.entity])
        if invariant:
            raise ModelError(f"以下变量在实体内不随时间变化，会被实体固定效应完全吸收：{invariant}。请从 x 中移除或改用 pooled / panel_re")

    absorbed: list[str] = []
    try:
        if kind == "pooled":
            mod = PooledOLS(y_p, exog)
        elif kind == "fe":
            try:
                mod = PanelOLS(y_p, exog, entity_effects=entity_effects, time_effects=time_effects, drop_absorbed=False)
                res = mod.fit(**cov_kw)
            except AbsorbingEffectError:
                # 任意数据源通用：与固定效应共线的变量（如随年份线性增长的经验年数）自动剔除并提示
                import warnings as _w

                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    mod = PanelOLS(y_p, exog, entity_effects=entity_effects, time_effects=time_effects, drop_absorbed=True)
                    res = mod.fit(**cov_kw)
                absorbed = [c for c in exog.columns if c not in res.params.index]
        elif kind == "re":
            mod = RandomEffects(y_p, exog)
        else:  # pragma: no cover
            raise ModelError(f"未知面板模型类型 {kind!r}")
        if kind != "fe":
            res = mod.fit(**cov_kw)
    except AbsorbingEffectError as e:
        raise ModelError(f"变量被固定效应完全吸收：{str(e).strip()}") from e
    except (ValueError, np.linalg.LinAlgError) as e:
        raise ModelError(f"{model_name} 估计失败：{e}") from e
    if absorbed:
        result.add_warning("yellow", "ABSORBED_DROPPED", f"以下变量与固定效应完全共线，已自动剔除：{absorbed}", "这些变量的效应无法与实体/时间效应分离；如需其效应请改用 pooled / RE 或去掉时间效应")

    _fill_from_linearmodels(result, res, alpha)
    names = list(res.params.index)

    # 拟合值 / 残差：FE 的 fitted 含固定效应，使 y = fitted + resid
    resid_p = res.resids
    xb_p = res.fitted_values.iloc[:, 0]
    if kind == "fe":
        fitted_p = xb_p + res.estimated_effects.iloc[:, 0]
    else:
        fitted_p = y_p.loc[xb_p.index] - resid_p
    fitted = _back_to_original(fitted_p, pdf, used_df, "fitted")
    resid = _back_to_original(resid_p, pdf, used_df, "resid")

    n_entities = int(used_df[config.entity].nunique())
    n_periods = int(used_df[config.time].nunique())
    result.fit_metrics = {
        "r2": float(res.rsquared),
        "r2_within": float(res.rsquared_within),
        "r2_between": float(res.rsquared_between),
        "r2_overall": float(res.rsquared_overall),
        "n_obs": int(res.nobs),
        "n_entities": n_entities,
        "n_periods": n_periods,
        "rmse": float(np.sqrt(np.nanmean(resid.to_numpy() ** 2))),
    }
    if kind == "fe" and time_effects:
        # linearmodels 的 rsquared_within 只对实体去均值，TWFE 下可能为负；这里给出实体 + 时间双向去均值的 within R²
        y_dm = _twoway_demean(y_p.loc[resid_p.index])
        sst = float((y_dm ** 2).sum())
        ssr = float((np.asarray(resid_p, dtype=float) ** 2).sum())
        result.fit_metrics["r2_within_twoway"] = float(1.0 - ssr / sst) if sst > 0 else float("nan")
        result.fit_metrics["r2_within_note"] = "r2_within = 仅实体去均值（linearmodels 定义，TWFE 下可为负）；r2_within_twoway = 实体 + 时间双向去均值"
    result.predictions = fitted

    cov_params = pd.DataFrame(np.asarray(res.cov, dtype=float), index=names, columns=names)
    result.artifacts = {
        "y": y,
        "X": X,  # 原始（未去均值）设计矩阵，含 const
        "resid": resid,
        "fitted": fitted,
        "cov_params": cov_params,
        "used_df": used_df,
        "fitted_model": res,
    }
    result.metadata = base_metadata(
        used_df, config, df_full=df,
        cov_type=cov, alpha=alpha,
        entity_effects=bool(entity_effects), time_effects=bool(time_effects),
        panel_model=kind, n_periods=n_periods,
    )
    if kind == "fe":
        # linearmodels 的 estimated_effects 是逐行的 α_i(+λ_t) 合计，不是分开的两组效应
        eff = res.estimated_effects.iloc[:, 0].astype(float)
        if time_effects:
            # 把 α_i + λ_t 拆开：从 λ = 0 出发交替按实体 / 时间取均值（交替投影），直到 λ 不再变化。
            # 非平衡面板下简单的按实体 / 按时间平均会各自混入对方的均值，导致两行效应重复计入。
            lam = eff * 0.0
            for _ in range(500):
                alpha_i = (eff - lam).groupby(level=0).transform("mean")
                lam_new = (eff - alpha_i).groupby(level=1).transform("mean")
                converged = float((lam_new - lam).abs().max()) < 1e-13
                lam = lam_new
                if converged:
                    break
            alpha_i = (eff - lam).groupby(level=0).transform("mean")
            result.metadata["entity_effects_estimates"] = {str(k): float(v) for k, v in alpha_i.groupby(level=0).first().items()}
            result.metadata["time_effects_estimates"] = {str(k): float(v) for k, v in lam.groupby(level=1).first().items()}
            result.metadata["effects_normalization"] = (
                "alternating_projection: α̂_i 与 λ̂_t 由 estimated_effects 从 λ = 0 起交替按实体 / 时间取均值分解得到；"
                "α̂_i + λ̂_t 逐行等于 estimated_effects（平衡面板下等价于 Σ_t λ̂_t = 0，即年份效应以其均值为零点）"
            )
        else:
            # 仅实体效应时 estimated_effects 在实体内恒定，按实体平均即精确的 α̂_i
            per_entity = eff.groupby(level=0).mean()
            result.metadata["entity_effects_estimates"] = {str(k): float(v) for k, v in per_entity.items()}
            result.metadata["effects_normalization"] = "entity_mean: α̂_i = estimated_effects 按实体平均（仅实体效应时逐行精确）"
    if kind == "re":
        theta = res.theta
        result.metadata["theta"] = float(np.asarray(theta).ravel()[0]) if np.ndim(theta) else float(theta)
        vd = res.variance_decomposition
        result.metadata["variance_decomposition"] = {str(k): float(v) for k, v in vd.items()}

    # 去缺失后完全消失的实体（如某国某些指标全缺）
    all_entities = set(df[config.entity].dropna().unique())
    dropped = sorted(str(e) for e in all_entities - set(used_df[config.entity].unique()))
    result.metadata["dropped_entities"] = dropped
    if dropped:
        result.add_warning(
            "yellow", "ENTITIES_DROPPED",
            f"{len(dropped)} 个实体因解释变量 / 因变量缺失而没有可用样本，已被剔除：{dropped}",
            suggestion="检查这些实体缺失的变量，考虑插补或从 x 中移除该变量", value=float(len(dropped)),
        )

    # 警告
    if n_periods < _MIN_PERIODS:
        result.add_warning("yellow", "FEW_PERIODS", f"时间期数仅 {n_periods}（< {_MIN_PERIODS}），面板内变异不足", suggestion="延长样本期或改用截面方法", value=float(n_periods))
    if cov == "clustered":
        result.metadata["n_clusters"] = n_entities
        if n_entities < _MIN_CLUSTERS:
            result.add_warning("yellow", "FEW_CLUSTERS", f"聚类（实体）数仅 {n_entities} 个（< {_MIN_CLUSTERS}），聚类标准误的渐近近似不可靠", suggestion="考虑 wild cluster bootstrap", value=float(n_entities))
    if entity_effects:
        result.add_warning("green", "FE_DROPS_TIME_INVARIANT", "实体固定效应吸收了所有不随时间变化的变量（如制度、地理），这些变量的效应不可识别", suggestion="关注随时间变化的解释变量；时不变变量用 panel_re 或交互项")
    return result


# ----------------------------------------------------------------------------- registered models

@register("pooled", studio="econometrics", description="Pooled OLS（面板数据混合回归，默认按实体聚类标准误）", panel=True)
def fit_pooled(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """Pooled OLS：忽略面板结构直接回归，含 const。

    options: cov ∈ {"clustered"（默认，按实体）, "robust", "unadjusted"}；alpha 默认 0.05。
    """
    return _fit_panel(df, config, model_name="pooled", kind="pooled", entity_effects=False, time_effects=False)


@register("panel_fe", studio="econometrics", description="实体固定效应 FE（options.time_effects=True 变为双向固定效应）", panel=True)
def fit_panel_fe(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """实体固定效应模型（within estimator），coefficients 不含 const。

    options
    -------
    cov          : "clustered"（默认，按实体）| "robust" | "unadjusted"；
    time_effects : True 时同时加入时间效应（双向固定效应）；
    alpha        : 置信区间水平，默认 0.05。

    metadata["entity_effects_estimates"]：各实体的 α̂_i 估计（仅实体效应时为 estimated_effects 按实体平均）；
    time_effects=True 时另有 metadata["time_effects_estimates"]（λ̂_t），两者由 estimated_effects 交替投影拆分，
    满足 α̂_i + λ̂_t = estimated_effects 逐行成立；归一化约定写在 metadata["effects_normalization"]。
    键为 ``str(索引值)``，时间键遵循 ``to_panel_index`` 的转换规则（见 ``qip.data.schema.panel_time_key``）。
    供 scenario / attribution 还原个体水平。
    """
    time_effects = bool(config.opt("time_effects", False))
    return _fit_panel(df, config, model_name="panel_fe", kind="fe", entity_effects=True, time_effects=time_effects)


@register("panel_twfe", studio="econometrics", description="双向固定效应 TWFE（实体 + 时间效应）", panel=True)
def fit_panel_twfe(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """双向固定效应：等价于 panel_fe 且 time_effects=True。"""
    return _fit_panel(df, config, model_name="panel_twfe", kind="fe", entity_effects=True, time_effects=True)


@register("panel_re", studio="econometrics", description="随机效应 RE（GLS，含 const）", panel=True)
def fit_panel_re(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """随机效应模型（Swamy-Arora 方差分量，GLS），coefficients 含 const。

    metadata["theta"] 为准去均值参数 θ（0 → Pooled，1 → FE）；
    metadata["variance_decomposition"] 为效应 / 残差方差分解。
    """
    return _fit_panel(df, config, model_name="panel_re", kind="re", entity_effects=False, time_effects=False)


# Hausman 检验以 FE 结果为主体注册；实现放在 hausman.py，此处 import 以便注册表懒加载时触发注册
from .hausman import hausman_test  # noqa: E402


@register("hausman", studio="econometrics", description="Hausman 检验（FE vs RE），返回 FE 结果并在 diagnostics 中给出建议", panel=True)
def fit_hausman(df: pd.DataFrame, config: ModelConfig) -> ModelResult:
    """Hausman 检验的 ModelResult 封装。

    coefficients / artifacts 取 FE 模型（按 config.opt("cov") 指定的标准误），
    diagnostics["hausman"] = {statistic, pvalue, df, recommendation}，并追加相应 warning。
    """
    out = hausman_test(df, config)
    fe: ModelResult = out["fe_result"]
    result = ModelResult(
        model="hausman",
        coefficients=dict(fe.coefficients),
        standard_errors=dict(fe.standard_errors),
        confidence_intervals=dict(fe.confidence_intervals),
        pvalues=dict(fe.pvalues),
        fit_metrics=dict(fe.fit_metrics),
        predictions=fe.predictions,
        warnings=list(fe.warnings),
        metadata=dict(fe.metadata),
        artifacts=dict(fe.artifacts),
    )
    result.diagnostics["hausman"] = {
        "statistic": out["statistic"],
        "pvalue": out["pvalue"],
        "df": out["df"],
        "recommendation": out["recommendation"],
        "level": out["level"],
        "message": out["message"],
        "re_coefficients": dict(out["re_result"].coefficients),
    }
    result.metadata["hausman"] = {k: out[k] for k in ("statistic", "pvalue", "df", "recommendation", "level")}
    result.add_warning(out["level"], "HAUSMAN", out["message"], suggestion=f"建议使用 {out['recommendation']} 模型", value=out["statistic"])
    return result


__all__ = ["fit_pooled", "fit_panel_fe", "fit_panel_twfe", "fit_panel_re", "fit_hausman", "hausman_test", "PANEL_COV_TYPES"]
