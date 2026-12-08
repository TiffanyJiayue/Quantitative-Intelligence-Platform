"""路线注册表：（数据结构 × 问题类型）→ 能走哪条分析路线、支持到什么程度。

不假装通用：每个组合都明确写“支持 / 部分支持 / 暂不支持”，不支持时给出最接近的替代。
结果变量支持范围依研究任务而异，见 OUTCOME_NOTE。
研究设计页、propose_design / run_analysis（MCP 与 API）、方法推荐、文档里的支持清单都读这一张表。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

STRUCTURES = ("panel", "cross_section", "time_series")
STRUCTURE_ZH = {"panel": "面板", "cross_section": "横截面", "time_series": "时间序列", "any": "任意结构"}
STATUS_ZH = {"supported": "支持", "partial": "部分支持", "unsupported": "暂不支持"}
STATUS_ICON = {"supported": "🟢", "partial": "🟡", "unsupported": "🔴"}
QUESTION_ORDER = ("describe", "association", "predict", "scenario", "causal")
OUTCOME_NOTE = "关联分析基础模型支持连续、二分类与计数结果；只有连续结果接通面板 FE/TWFE 阶梯。预测支持连续与二分类；其他结果可识别但不代表可运行。"


@dataclass(frozen=True)
class Route:
    question_type: str
    structure: str  # panel / cross_section / time_series / any
    status: str  # supported / partial / unsupported
    page: str  # 界面页面 key（unsupported 时为空）
    methods: tuple[str, ...]
    needs: tuple[str, ...]  # 设计里必须具备什么
    note: str
    alternative: str = ""

    @property
    def key(self) -> str:
        return f"{self.question_type}:{self.structure}"

    @property
    def runnable(self) -> bool:
        return self.status != "unsupported"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update({"key": self.key, "runnable": self.runnable, "status_zh": STATUS_ZH[self.status], "structure_zh": STRUCTURE_ZH[self.structure]})
        return d


ROUTES: tuple[Route, ...] = (
    Route("describe", "any", "supported", "overview", ("descriptive", "correlation", "trend", "outliers", "quality"), (), "分布、趋势、缺失、异常与相关；不涉及模型假设。"),
    Route("association", "panel", "supported", "econ", ("linear_regression", "logistic_regression", "poisson_regression", "pooled", "panel_fe", "panel_twfe", "panel_re", "hausman", "mundlak", "driscoll_kraay", "robustness_matrix", "evidence_engine"),
          ("结果变量 Y", "实体与时间字段"), "基础 OLS / Logistic / Poisson 可运行；仅连续结果可进入面板 FE/TWFE 阶梯、稳健性矩阵和一键报告。基础模型需另行核对组内相关与推断。"),
    Route("association", "cross_section", "partial", "econ", ("linear_regression", "logistic_regression", "poisson_regression", "ols", "ols_standardized", "ridge", "lasso"), ("结果变量 Y",),
          "基础 OLS / Logistic / Poisson 可在关联分析运行；没有面板固定效应阶梯、稳健性矩阵、证据卡与一键报告。",
          "在“关联分析”运行基础模型；专家模式的“自由拟合”另提供 OLS / Ridge / Lasso。"),
    Route("association", "time_series", "partial", "econ", ("linear_regression", "logistic_regression", "poisson_regression", "adf"), ("结果变量 Y", "可靠时间字段"),
          "仅能运行基础关联模型及有限 HAC 推断；不等于已处理趋势、非平稳性和全部时序依赖，也没有专门时间序列回归路线。",
          "先在探索分析检查趋势、平稳性和自相关；谨慎解释基础关联估计。"),
    Route("predict", "panel", "supported", "ml", ("prediction_readiness", "rolling_validation", "naive_baseline", "linear", "logistic", "ridge", "elastic_net", "error_analysis"),
          ("结果变量 Y", "预测距离", "预测时可用的信息"), "连续或二分类结果可进入 Prediction Workflow；正向预测须确认距离、日历时间和特征可用性，使用滚动验证与封存测试期。核心 XGBoost 属于独立专家拟合，不在此工作流。"),
    Route("predict", "cross_section", "supported", "ml", ("prediction_readiness", "train_validation_test", "kfold", "naive_baseline", "linear", "logistic", "ridge", "elastic_net", "error_analysis"),
          ("结果变量 Y", "预测时可用的信息"), "连续或二分类结果可进入 Prediction Workflow；按训练 / 验证 / 测试分离评估，分组重复观察需要分组验证。"),
    Route("predict", "time_series", "partial", "ml", ("rolling_validation", "naive_baseline", "linear_lagged_features", "logistic", "error_analysis"),
          ("结果变量 Y", "预测距离", "时间字段"), "连续或二分类结果可配置时间顺序预测；须确认距离、可靠日历周期和特征可用时间。ARIMA / ETS / VAR 尚未接通。"),
    Route("scenario", "panel", "supported", "scen", ("whatif", "support_check", "evidence_use"), ("已拟合的关联模型",), "模型内条件预测 + 三层数据支持度 + 证据用途；不是政策效果。"),
    Route("scenario", "cross_section", "partial", "scen", ("whatif",), ("已拟合的 OLS 模型",), "OLS 模型的 What-if；没有证据卡，因此没有“证据用途”分级。", "先在“关联分析”专家模式的“自由拟合”里拟合 OLS。"),
    Route("scenario", "time_series", "unsupported", "", (), (), "没有时间序列模型可供推演。", "在“探索分析”看趋势。"),
    Route("causal", "panel", "supported", "causal", ("did", "event_study", "synthetic_control"), ("处理变量与处理时点", "对照组"),
          "需要先在“因果分析”里定义处理；一键报告 / MCP 目前没有因果估计（因果归因显示“未估计”）。"),
    Route("causal", "cross_section", "supported", "causal", ("regression_adjustment", "psm", "ipw", "aipw"), ("0/1 处理变量", "可观测的混杂变量"),
          "依赖“无未观测混杂”的假设；用平衡检验与重叠检查核对。"),
    Route("causal", "time_series", "unsupported", "", (), (), "没有时间序列因果方法（如中断时间序列、结构时间序列）。", "把多个单元整理成面板后用 DID / 合成控制。"),
)

_INDEX = {(r.question_type, r.structure): r for r in ROUTES}


def route_for(structure: str, question_type: str) -> Route:
    """（数据结构, 问题类型）→ 路线。describe 与结构无关；未知结构按横截面处理。"""
    if question_type == "describe":
        return _INDEX[("describe", "any")]
    s = structure if structure in STRUCTURES else "cross_section"
    return _INDEX.get((question_type, s)) or _INDEX[("association", s)]


@dataclass(frozen=True)
class CausalMethodCheck:
    """Entry readiness, not a verdict on causal identification assumptions."""

    method: str
    status: str  # applicable | needs_configuration | not_applicable
    reason: str


def binary_treatment_candidates(df: pd.DataFrame, *, exclude: tuple[str, ...] = ()) -> list[str]:
    """Find 0/1 columns with both groups; never designate one as treatment."""
    candidates = []
    for col in df.columns:
        if col in exclude:
            continue
        values = pd.to_numeric(df[col].dropna(), errors="coerce")
        if len(values) and not values.isna().any() and set(values.unique()) == {0, 1}:
            candidates.append(col)
    return candidates


def causal_method_checks(
    df: pd.DataFrame,
    structure: str,
    *,
    outcome: str | None = None,
    treatment: str | None = None,
    confounders: list[str] | tuple[str, ...] = (),
    entity: str | None = None,
    time: str | None = None,
    treatment_time: Any = None,
    treated_unit: Any = None,
    snapshot_time: Any = None,
) -> dict[str, CausalMethodCheck]:
    """Check current data and *selected* roles against the methods in causal Routes.

    This is a cheap preflight for UI entry and Run enablement. Runners remain the
    authority on estimation and diagnostics; an applicable result says nothing
    about exchangeability, parallel trends, spillovers or overlap.
    """
    panel_methods = route_for("panel", "causal").methods
    cross_methods = route_for("cross_section", "causal").methods
    checks: dict[str, CausalMethodCheck] = {}

    def put(method: str, status: str, reason: str) -> None:
        checks[method] = CausalMethodCheck(method, status, reason)

    for method in (*panel_methods, *cross_methods):
        is_panel_method = method in panel_methods
        if structure == "time_series" or (is_panel_method and structure != "panel"):
            put(method, "not_applicable", "当前数据结构不支持该因果方法")
            continue
        if structure == "cross_section" and not treatment and not binary_treatment_candidates(df, exclude=(outcome,) if outcome else ()):
            put(method, "not_applicable", "当前样本没有可选择的 0/1 处理候选列")
            continue
        if is_panel_method and (not entity or not time or entity not in df or time not in df):
            put(method, "not_applicable", "面板方法需要实体和时间字段")
            continue
        if is_panel_method and df.duplicated([entity, time]).any():
            put(method, "not_applicable", "实体与时间组合重复；须先核对面板观测单位")
            continue
        if not outcome:
            put(method, "needs_configuration", "请由研究者选择结果变量")
            continue
        if outcome not in df or not pd.api.types.is_numeric_dtype(df[outcome]) or not df[outcome].notna().any():
            put(method, "not_applicable", "结果变量缺失或不是可用的数值列")
            continue
        if outcome in confounders or treatment == outcome:
            put(method, "not_applicable", "结果变量不能同时作为处理或协变量")
            continue
        if any(c not in df or c in (entity, time, treatment) or not pd.api.types.is_numeric_dtype(df[c]) for c in confounders):
            put(method, "not_applicable", "协变量必须是与处理、实体、时间不同的数值列")
            continue

        if is_panel_method:
            periods = pd.to_numeric(df[time].dropna(), errors="coerce")
            if periods.isna().any() or periods.nunique() < 2 or df[entity].nunique() < 2:
                put(method, "not_applicable", "面板方法需要可比较的多个实体和数值时期")
                continue
            if treatment_time is None:
                put(method, "needs_configuration", "请由研究者指定处理时点")
                continue
            try:
                cutoff = float(treatment_time)
            except (TypeError, ValueError):
                put(method, "not_applicable", "处理时点必须与数值时间字段可比较")
                continue
            n_pre = int((periods.unique() < cutoff).sum())
            n_post = int((periods.unique() >= cutoff).sum())
            if n_pre < (2 if method in {"event_study", "synthetic_control"} else 1) or n_post < 1:
                put(method, "not_applicable", "处理时点前后没有足够的观测期")
                continue
            if method == "synthetic_control":
                if treated_unit is None:
                    put(method, "needs_configuration", "请由研究者指定处理单元")
                    continue
                if treated_unit not in set(df[entity].dropna()):
                    put(method, "not_applicable", "处理单元不在当前数据中")
                    continue
                wide = df.pivot_table(index=time, columns=entity, values=outcome, aggfunc="mean")
                if treated_unit not in wide or wide[treated_unit].isna().any() or sum(c != treated_unit and wide[c].notna().all() for c in wide) < 2:
                    put(method, "not_applicable", "处理单元或至少两个供体缺少完整结果路径")
                    continue
                put(method, "applicable", "可进入估计；前期拟合与识别假设仍需检查")
                continue

        work = df
        if not is_panel_method and structure == "panel":
            if snapshot_time is None:
                put(method, "needs_configuration", "请由研究者选择单期横截面样本")
                continue
            work = df.loc[df[time] == snapshot_time]
            if work.empty:
                put(method, "not_applicable", "所选时期没有可用观测")
                continue
        if not treatment:
            put(method, "needs_configuration", "请由研究者选择 0/1 处理变量")
            continue
        if treatment not in work:
            put(method, "not_applicable", "处理变量不在当前样本中")
            continue
        if is_panel_method and df.groupby(entity)[treatment].nunique(dropna=True).gt(1).any():
            put(method, "not_applicable", "当前面板入口需要实体内固定的 0/1 处理组标识")
            continue
        needed = [outcome, treatment, *confounders, *([time] if is_panel_method else [])]
        sample = work[needed].dropna()
        values = pd.to_numeric(sample[treatment], errors="coerce")
        if values.isna().any() or set(values.unique()) != {0, 1}:
            put(method, "not_applicable", "有效样本缺少同时存在的 0/1 处理组与对照组")
            continue
        if len(sample) <= len(confounders) + 2:
            put(method, "not_applicable", "有效样本量不足以估计所选协变量")
            continue
        if method == "did":
            sample_time = pd.to_numeric(sample[time], errors="coerce")
            post = sample_time >= cutoff
            if any(not ((values == group) & (post == is_post)).any() for group in (0, 1) for is_post in (False, True)):
                put(method, "not_applicable", "DID 需要处理组与对照组在处理前后都有有效观测")
                continue
        put(method, "applicable", "可进入估计；协变量、重叠性与识别假设仍需检查")
    return checks


def support_matrix() -> pd.DataFrame:
    """行 = 问题类型，列 = 数据结构，值 = “🟢 支持 / 🟡 部分支持 / 🔴 暂不支持”。"""
    from .design import FLOW_QUESTIONS

    rows = []
    for q in QUESTION_ORDER:
        row = {"问题": FLOW_QUESTIONS[q]}
        for s in STRUCTURES:
            r = route_for(s, q)
            row[STRUCTURE_ZH[s]] = f"{STATUS_ICON[r.status]} {STATUS_ZH[r.status]}"
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = ["Route", "ROUTES", "STRUCTURES", "STRUCTURE_ZH", "STATUS_ZH", "STATUS_ICON", "OUTCOME_NOTE", "route_for", "support_matrix", "CausalMethodCheck", "binary_treatment_candidates", "causal_method_checks"]
