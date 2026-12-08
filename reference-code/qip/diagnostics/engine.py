"""Diagnostic Engine：对 ModelResult 运行全部适用的诊断检验并写回 diagnostics / warnings。

不输出总分；每个检验独立 try/except，一个失败不影响其他。
"""
from __future__ import annotations

import math
import traceback
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from qip.core.result import LEVEL_ORDER, ModelResult

from . import tests as T
from .stability import coefficient_stability, within_design

# 检验名称（顺序即 traffic_light_table 的行顺序）
TEST_ORDER: tuple[str, ...] = (
    "vif", "breusch_pagan", "white", "durbin_watson", "breusch_godfrey", "wooldridge_ar", "pesaran_cd",
    "jarque_bera", "adf",
    "cips", "influence", "sample_adequacy", "coefficient_stability",
)

DIAGNOSTIC_GLOSSARY: dict[str, str] = {
    "vif": "方差膨胀因子：衡量解释变量之间的多重共线性，VIF > 10 表示该变量几乎能被其他变量线性解释，系数标准误被严重放大。固定效应模型按组内（去均值后）变异计算——FE / TWFE 的系数只由组内变异识别，水平值之间的共线性与之无关。",
    "breusch_pagan": "Breusch–Pagan 检验：检验残差方差是否随解释变量变化（异方差）；显著说明普通标准误不可信，应使用稳健标准误。",
    "white": "White 检验：更一般的异方差检验（含平方项与交互项），也能捕捉函数形式误设。",
    "durbin_watson": "Durbin–Watson：残差一阶自相关统计量，约等于 2(1−ρ)；接近 2 表示无自相关。",
    "breusch_godfrey": "Breusch–Godfrey 检验：检验残差是否存在高阶（多期）自相关，显著时标准误与 t 检验失效。",
    "wooldridge_ar": "Wooldridge 面板序列相关检验：检验面板个体内误差是否跨期相关；显著时应使用按实体聚类的标准误。",
    "pesaran_cd": "Pesaran CD 横截面相关检验：检验同一时期不同实体的残差是否相关（共同的全球冲击）；显著时应加入时间固定效应并使用 Driscoll–Kraay 标准误。",
    "jarque_bera": "Jarque–Bera 检验：用偏度与峰度检验残差是否正态；小样本下非正态会影响 t/F 检验的可靠性。",
    "cips": "Pesaran (2007) CIPS 面板单位根检验：每个实体的 ADF 回归加入截面均值以吸收共同因子（允许横截面相关），CIPS = 各实体 t 统计量均值；临界值按同样 N、T 做 Monte Carlo 模拟（2000 次）。一阶差分均值明显非零（含漂移）的变量自动改用含趋势项的 Case III，避免把带漂移的随机游走误判为平稳。不拒绝单位根时判“平稳性不确定”（黄），不判红。",
    "adf": "逐实体 ADF 单位根检验：判断变量是否平稳；非平稳变量的水平值回归可能产生伪回归。",
    "influence": "Cook's distance 影响点：度量单个观测对全部系数的影响；大量影响点意味着结果被少数观测驱动。",
    "sample_adequacy": "样本充足性：每个参数的观测数与聚类数量；过少会导致系数不稳定、聚类标准误偏小。",
    "coefficient_stability": "系数稳定性：在前后半段（或分组）子样本上重估，看系数符号是否翻转；翻转说明效应不稳定或存在结构性断点。固定效应模型在每个子样本内重新去均值后估计（即子样本的 FE / TWFE 系数），显著性参照集取主模型自己的 p 值。",
}

# 检验 → 警告码
_CODE: dict[str, str] = {
    "vif": "VIF_HIGH",
    "breusch_pagan": "HETEROSKEDASTICITY",
    "white": "HETEROSKEDASTICITY",
    "durbin_watson": "AUTOCORRELATION",
    "breusch_godfrey": "AUTOCORRELATION",
    "wooldridge_ar": "SERIAL_CORR_PANEL",
    "pesaran_cd": "CROSS_SECTIONAL_DEPENDENCE",
    "jarque_bera": "NON_NORMAL_RESID",
    "adf": "UNIT_ROOT",
    "influence": "INFLUENTIAL_OBS",
    "coefficient_stability": "COEF_UNSTABLE",
}

_ROBUST_NOTE_HET = "（已使用稳健标准误，推断已受保护，警告等级下调一级）"
_ROBUST_NOTE_AR = "（已使用聚类 / HAC 标准误，推断已受保护，警告等级下调一级）"


def _unavailable(exc: Exception) -> dict[str, Any]:
    return {"statistic": None, "pvalue": None, "level": "yellow", "detail": {"error": str(exc), "error_type": type(exc).__name__, "unavailable": True},
            "message": f"检验不可用: {exc}", "suggestion": ""}


def _downgrade(level: str) -> str:
    return {"red": "yellow", "yellow": "green", "green": "green"}[level]


def _is_robust(cov_type: str) -> tuple[bool, bool]:
    """返回 (异方差受保护, 自相关受保护)。HC* 只防异方差；clustered / HAC / Driscoll–Kraay（Bartlett 核 HAC）同时防异方差与自相关。"""
    ct = (cov_type or "nonrobust").lower()
    if ct in ("nonrobust", "none", ""):
        return False, False
    dk = "driscoll" in ct or "kraay" in ct or "kernel" in ct
    het = ct.startswith("hc") or "cluster" in ct or "hac" in ct or ct == "robust" or dk
    ar = "cluster" in ct or "hac" in ct or dk
    return het, ar


def _resid_sorted_by_time(resid: pd.Series, used_df: Optional[pd.DataFrame], time: Optional[str]) -> pd.Series:
    if used_df is None or time is None or time not in used_df.columns or len(used_df) != len(resid):
        return resid
    order = np.argsort(used_df[time].to_numpy(), kind="mergesort")
    return pd.Series(resid.to_numpy()[order], index=resid.index[order])


def _protect(out: dict[str, Any], level: str, note: str) -> None:
    """稳健 / 聚类标准误已保护推断：表中 level 改为有效等级（下调一级），raw_level 保留检验原始等级。"""
    out["raw_level"] = out.get("raw_level", out["level"])
    out["level"] = level
    out["protected"] = True
    out["message"] += note


_DK_COMPANION_NOTE = "（报告中的推断已用 Driscoll–Kraay 标准误复核——见证据卡“推断稳健性”维度；按实体聚类的 SE 本身不防横截面相关，警告等级下调一级）"


def protect_with_dk_companion(result: ModelResult, note: str = _DK_COMPANION_NOTE) -> bool:
    """主模型用聚类 SE 但报告同时给出了 Driscoll–Kraay 复核时，把横截面相关（Pesaran CD）警告下调一级。

    只改 pesaran_cd 这一项（表中 level 与 warnings 同步，raw_level 保留），返回是否发生了下调。
    """
    out = result.diagnostics.get("pesaran_cd")
    if not isinstance(out, dict) or out.get("level") not in ("yellow", "red") or out.get("protected"):
        return False
    new = _downgrade(out["level"])
    _protect(out, new, note)
    out.setdefault("detail", {})["robust_se_note"] = "driscoll_kraay companion"
    keep = []
    for w in result.warnings:
        if w.code == "CROSS_SECTIONAL_DEPENDENCE":
            if new == "green":
                continue
            w.level = new
            w.message += note
        keep.append(w)
    result.warnings = keep
    return True


def _within_arrays(used_df: Optional[pd.DataFrame], entity: Optional[str], time: Optional[str], n: int, twoway: bool) -> Optional[dict[str, Any]]:
    """固定效应模型的组内分组向量；长度不匹配时返回 None（退回原始设计矩阵）。"""
    if used_df is None or not entity or entity not in used_df.columns or len(used_df) != n:
        return None
    if twoway and (not time or time not in used_df.columns):
        return None
    return {"entity": used_df[entity].to_numpy(), "time": used_df[time].to_numpy() if twoway else None}


def diagnose(result: ModelResult, df: Optional[pd.DataFrame] = None, *, tests: Optional[list[str]] = None) -> ModelResult:
    """对回归类 ModelResult 运行全部适用的诊断检验。

    读取 ``result.artifacts``（y, X, resid, fitted_model, used_df）与 ``result.metadata["config"]``（entity / time），
    就地写入 ``result.diagnostics[name]``（结构见 tests 模块）并追加 Warning：
    VIF_HIGH / COLLINEARITY_PERFECT / HETEROSKEDASTICITY / AUTOCORRELATION / SERIAL_CORR_PANEL /
    NON_NORMAL_RESID / UNIT_ROOT / INFLUENTIAL_OBS / SMALL_SAMPLE / FEW_CLUSTERS / COEF_UNSTABLE。

    - 面板数据（config 有 entity 与 time）跑 Wooldridge 序列相关与逐实体 ADF；非面板跑 DW / Breusch–Godfrey。
    - ``metadata["cov_type"]`` 为 HC* 时异方差警告下调一级；为 clustered / HAC 时异方差与自相关警告都下调一级
      （diagnostics 中保留检验原始 level，message 附注）。
    - 固定效应模型（metadata.entity_effects）：VIF 与系数稳定性都在组内（去均值后）设计上计算，与主模型同一估计量。
    - Pesaran CD 显著时发 CROSS_SECTIONAL_DEPENDENCE 警告；仅 Driscoll–Kraay 标准误能将其下调一级（聚类 SE 不防横截面相关）。
    - 每个检验独立 try/except，失败记为 ``{"level": "yellow", "message": "检验不可用: ..."}``。
    - ``tests`` 可指定只运行的检验名子集（见 TEST_ORDER）。

    返回同一个 result（就地修改）。
    """
    art = result.artifacts or {}
    y: Optional[pd.Series] = art.get("y")
    X: Optional[pd.DataFrame] = art.get("X")
    resid: Optional[pd.Series] = art.get("resid")
    fm = art.get("fitted_model")
    used_df: Optional[pd.DataFrame] = art.get("used_df")
    if resid is not None and not isinstance(resid, pd.Series):
        resid = pd.Series(np.asarray(resid, dtype=float), index=X.index if isinstance(X, pd.DataFrame) else None)
    if X is not None and not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X, dtype=float))

    cfg = result.metadata.get("config") or {}
    entity = cfg.get("entity")
    time = cfg.get("time")
    x_names = list(cfg.get("x") or [])
    y_name = cfg.get("y")
    has_time = bool(time and used_df is not None and time in used_df.columns)
    is_panel = bool(entity and has_time and entity in used_df.columns)
    cov_type = str(result.metadata.get("cov_type", "nonrobust"))
    het_protected, ar_protected = _is_robust(cov_type)

    wanted = set(tests) if tests else set(TEST_ORDER)
    is_sm_ols = fm is not None and hasattr(fm, "resid") and hasattr(fm, "model") and hasattr(getattr(fm, "model", None), "exog")

    def run(name: str, fn: Callable[..., dict[str, Any]], *args: Any, **kw: Any) -> Optional[dict[str, Any]]:
        if name not in wanted:
            return None
        try:
            out = fn(*args, **kw)
        except Exception as exc:  # noqa: BLE001 —— 一个检验失败不影响其他
            out = _unavailable(exc)
        out.setdefault("raw_level", out.get("level"))  # 检验本身的等级；level 为考虑稳健标准误保护后的有效等级
        result.diagnostics[name] = out
        return out

    protect = _protect
    fe_within = None
    if result.metadata.get("entity_effects") and X is not None and y is not None:
        fe_within = _within_arrays(used_df, entity, time, len(X), bool(result.metadata.get("time_effects")))

    # ------------------------------------------------------------- 共线性
    if X is not None:
        if fe_within is not None:
            # FE / TWFE 系数只由组内变异识别：VIF 按去均值后的设计矩阵计算；水平值 VIF 另存为 vif_levels 供参考
            _, X_w = within_design(pd.Series(np.asarray(y, dtype=float), index=X.index), X, fe_within["entity"], fe_within["time"])
            out = run("vif", T.vif_test, X_w)
            if out and not out["detail"].get("unavailable"):
                out["message"] = "组内（固定效应去均值后）" + out["message"]
                out["detail"]["estimator"] = "within:entity+time" if fe_within["time"] is not None else "within:entity"
                try:
                    out["detail"]["vif_levels"] = T.vif_test(X)["detail"].get("vif")
                except Exception:  # noqa: BLE001
                    out["detail"]["vif_levels"] = None
        else:
            out = run("vif", T.vif_test, X)
        if out and out["level"] != "green":
            code = "COLLINEARITY_PERFECT" if out.get("detail", {}).get("code") == "COLLINEARITY_PERFECT" else "VIF_HIGH"
            result.add_warning(out["level"], code, out["message"], out["suggestion"], out["statistic"])

    # ------------------------------------------------------------- 异方差
    if resid is not None and X is not None:
        bp = run("breusch_pagan", T.breusch_pagan, resid, X)
        wh = run("white", T.white_test, resid, X)
        cands = [o for o in (bp, wh) if o and not o["detail"].get("unavailable") and o["level"] != "green"]
        if cands:
            worst = max(cands, key=lambda o: LEVEL_ORDER[o["level"]])
            level, msg = worst["level"], worst["message"]
            if het_protected:
                level = _downgrade(level)
                for o in cands:
                    protect(o, _downgrade(o["level"]), _ROBUST_NOTE_HET)
                    o["detail"]["robust_se_note"] = f"cov_type={cov_type}"
                msg = worst["message"]
            if level != "green":
                result.add_warning(level, "HETEROSKEDASTICITY", msg, worst["suggestion"], worst["statistic"])

    # ------------------------------------------------------------- 自相关
    if resid is not None:
        if is_panel:
            out = run("wooldridge_ar", T.wooldridge_panel_ar, resid, used_df, entity, time)
            out_cd = run("pesaran_cd", T.pesaran_cd, resid, used_df, entity, time)
            if out_cd and not out_cd["detail"].get("unavailable") and out_cd["level"] != "green":
                level_cd, msg_cd = out_cd["level"], out_cd["message"]
                if "driscoll" in cov_type.lower() or "kraay" in cov_type.lower():
                    # 只有 Driscoll–Kraay 对横截面相关稳健；按实体聚类的 SE 不防 CD
                    level_cd = _downgrade(level_cd)
                    protect(out_cd, level_cd, "（已使用 Driscoll–Kraay 标准误，推断已受保护，警告等级下调一级）")
                    out_cd["detail"]["robust_se_note"] = f"cov_type={cov_type}"
                    msg_cd = out_cd["message"]
                if level_cd != "green":
                    result.add_warning(level_cd, "CROSS_SECTIONAL_DEPENDENCE", msg_cd, out_cd["suggestion"], out_cd["statistic"])
            if out and not out["detail"].get("unavailable") and out["level"] != "green":
                level, msg = out["level"], out["message"]
                if ar_protected:
                    level = _downgrade(level)
                    protect(out, level, _ROBUST_NOTE_AR)
                    out["detail"]["robust_se_note"] = f"cov_type={cov_type}"
                    msg = out["message"]
                if level != "green":
                    result.add_warning(level, "SERIAL_CORR_PANEL", msg, out["suggestion"], out["statistic"])
        else:
            r_sorted = _resid_sorted_by_time(resid, used_df, time)
            dw = run("durbin_watson", T.durbin_watson, r_sorted)
            bg = run("breusch_godfrey", T.breusch_godfrey, fm, 2) if is_sm_ols else None
            cands = [o for o in (dw, bg) if o and not o["detail"].get("unavailable") and o["level"] != "green"]
            if cands:
                worst = max(cands, key=lambda o: LEVEL_ORDER[o["level"]])
                level, msg = worst["level"], worst["message"]
                if ar_protected:
                    level = _downgrade(level)
                    for o in cands:
                        protect(o, _downgrade(o["level"]), _ROBUST_NOTE_AR)
                        o["detail"]["robust_se_note"] = f"cov_type={cov_type}"
                    msg = worst["message"]
                elif het_protected:
                    worst["detail"]["robust_se_note"] = f"cov_type={cov_type} 只防异方差，不防自相关"
                if level != "green":
                    result.add_warning(level, "AUTOCORRELATION", msg, worst["suggestion"], worst["statistic"])

    # ------------------------------------------------------------- 正态性
    if resid is not None:
        out = run("jarque_bera", T.jarque_bera, resid)
        if out and not out["detail"].get("unavailable") and out["level"] != "green":
            result.add_warning(out["level"], "NON_NORMAL_RESID", out["message"], out["suggestion"], out["statistic"])

    # ------------------------------------------------------------- 单位根
    if has_time and used_df is not None:
        cols = [c for c in ([y_name] if y_name else []) + x_names if c in used_df.columns]
        r_aligned = resid if (resid is not None and len(resid) == len(used_df)) else None
        if r_aligned is not None:
            r_aligned = pd.Series(r_aligned.to_numpy(), index=used_df.index)
        out = run("adf", T.adf_panel, used_df, cols, entity if is_panel else None, time, None, r_aligned)
        if out and not out["detail"].get("unavailable") and out["level"] == "red" and (is_panel or out["detail"].get("short_panel")):
            # 面板（逐实体 ADF 在 T 较短时功效低，主判据交给 CIPS）或短序列：单位根疑虑最多判黄（“平稳性不确定”）
            out["raw_level"] = "red"
            out["level"] = "yellow"
            out["message"] += ("（逐实体 ADF 功效低：判为“平稳性不确定”而非“确认单位根”，请用面板单位根检验 / CIPS 确认）" if is_panel
                               else "（序列较短，ADF 功效低：判为“平稳性不确定”而非“确认单位根”）")
        elif out and not out["detail"].get("unavailable") and out["level"] == "red":
            # 单一长序列：保留红灯——水平值回归可能是伪回归，面板单位根检验不适用
            out["message"] += "（单一序列且期数充足：保留红灯。建议对非平稳变量差分，或做协整检验后再解释水平值回归）"
        cips = None
        if is_panel and "cips" in wanted:
            from .panel_unit_root import cips_test

            cips = run("cips", cips_test, used_df, cols, entity, time, lags=1, reps=int(result.metadata.get("cips_reps", 2000)), resid=r_aligned)
        if cips and not cips["detail"].get("unavailable"):
            # 面板平稳性评估：主判据 CIPS（允许横截面相关）；逐实体 ADF 降为辅助证据，不再单独亮灯
            if out and not out["detail"].get("unavailable"):
                out["raw_level"] = out.get("raw_level", out["level"])
                out["level"] = "green"
                out["auxiliary"] = True
                out["message"] = "【辅助证据，主判据为 CIPS】" + out["message"]
                out["suggestion"] = ""
            cips["message"] = "【平稳性主判据】" + cips["message"]
            if cips["level"] != "green":
                result.add_warning(cips["level"], "UNIT_ROOT", cips["message"], cips["suggestion"], cips["statistic"])
        elif out and not out["detail"].get("unavailable") and out["level"] != "green":
            result.add_warning(out["level"], "UNIT_ROOT", out["message"], out["suggestion"], out["statistic"])

    # ------------------------------------------------------------- 影响点
    if resid is not None or fm is not None:
        if is_sm_ols and hasattr(fm, "get_influence"):
            out = run("influence", T.influence, fm)
        elif resid is not None and X is not None:
            out = run("influence", T.influence, None, resid, X)
        else:
            out = None
        if out and not out["detail"].get("unavailable") and out["level"] != "green":
            result.add_warning(out["level"], "INFLUENTIAL_OBS", out["message"], out["suggestion"], out["statistic"])

    # ------------------------------------------------------------- 样本充足性
    n_obs = result.metadata.get("n_obs") or result.fit_metrics.get("n_obs") or (len(resid) if resid is not None else None)
    n_params = len(result.coefficients) or (X.shape[1] if X is not None else 0)
    if n_obs and n_params:
        n_clusters = None
        if "cluster" in cov_type.lower() and entity and used_df is not None and entity in used_df.columns:
            n_clusters = int(used_df[entity].nunique())
        elif "cluster" in cov_type.lower() and result.metadata.get("n_entities"):
            n_clusters = int(result.metadata["n_entities"])
        out = run("sample_adequacy", T.sample_adequacy, int(n_obs), int(n_params), n_clusters)
        if out and not out["detail"].get("unavailable"):
            d = out["detail"]
            if d.get("sample_level") and d["sample_level"] != "green":
                result.add_warning(d["sample_level"], "SMALL_SAMPLE", f"样本量偏小：{d['n_obs']} 个观测估计 {d['n_params']} 个参数（每参数 {d['obs_per_param']:.1f} 个）。",
                                   "减少解释变量或扩大样本。", d["obs_per_param"])
            if d.get("cluster_level") and d["cluster_level"] != "green":
                result.add_warning(d["cluster_level"], "FEW_CLUSTERS", f"聚类数量偏少：{d['n_clusters']} 个聚类，聚类标准误可能偏小。",
                                   "使用 wild cluster bootstrap 或 t(G−1) 临界值。", float(d["n_clusters"]))

    # ------------------------------------------------------------- 系数稳定性
    if y is not None and X is not None:
        # 固定效应模型：在每个子样本内去均值后重估（= 子样本的 FE / TWFE 系数），显著性参照集用主模型 p 值
        out = run("coefficient_stability", coefficient_stability, y, X, used_df, time if has_time else None, within=fe_within, ref_pvalues=dict(result.pvalues) if result.pvalues else None)
        if out and not out["detail"].get("unavailable") and out["level"] != "green":
            result.add_warning(out["level"], "COEF_UNSTABLE", out["message"], out["suggestion"], out["statistic"])

    result.metadata.setdefault("diagnostics_run", [])
    result.metadata["diagnostics_run"] = [n for n in TEST_ORDER if n in result.diagnostics]
    return result


def traffic_light_table(result: ModelResult) -> pd.DataFrame:
    """把 result.diagnostics 整理成红绿灯表：test / statistic / pvalue / level / message / suggestion。"""
    rows = []
    names = [n for n in TEST_ORDER if n in result.diagnostics] + [n for n in result.diagnostics if n not in TEST_ORDER]
    for n in names:
        d = result.diagnostics[n]
        if not isinstance(d, dict):
            continue
        rows.append({"test": n, "statistic": d.get("statistic"), "pvalue": d.get("pvalue"), "level": d.get("level"), "raw_level": d.get("raw_level", d.get("level")),
                     "message": d.get("message", ""), "suggestion": d.get("suggestion", "")})
    return pd.DataFrame(rows, columns=["test", "statistic", "pvalue", "level", "raw_level", "message", "suggestion"])


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"{v:.3f}" if isinstance(v, (int, float)) else str(v)


def diagnostic_summary_text(result: ModelResult) -> str:
    """生成中文诊断摘要：先列红色项，再列黄色项，最后一句说明绿色项数量。不输出总分。"""
    diag = {k: v for k, v in result.diagnostics.items() if isinstance(v, dict) and "level" in v}
    if not diag:
        return "尚未运行诊断检验。"
    reds = [(k, v) for k, v in diag.items() if v["level"] == "red"]
    yellows = [(k, v) for k, v in diag.items() if v["level"] == "yellow"]
    greens = [k for k, v in diag.items() if v["level"] == "green"]
    protected = [k for k, v in diag.items() if v.get("protected")]
    auxiliary = [k for k, v in diag.items() if v.get("auxiliary")]
    lines = [f"诊断摘要：共 {len(diag)} 项检验，{len(reds)} 项红色，{len(yellows)} 项黄色，{len(greens)} 项绿色。红 = 当前结论不应发布，须先处理；黄 = 可以看，但须注明限制；绿 = 未发现明显问题。"
             + (f" 其中 {len(protected)} 项（{', '.join(protected)}）已由稳健 / 聚类标准误保护，按有效等级显示。" if protected else "")
             + (f" {', '.join(auxiliary)} 为辅助证据（平稳性主判据为 CIPS），不单独亮灯。" if auxiliary else "")]
    if reds:
        lines.append("")
        lines.append("【红色 · 结论不应发布，须先处理】")
        for k, v in reds:
            lines.append(f"- {k}：{v.get('message', '')}" + (f" 建议：{v['suggestion']}" if v.get("suggestion") else ""))
    if yellows:
        lines.append("")
        lines.append("【黄色 · 可以看，但须注明限制】")
        for k, v in yellows:
            lines.append(f"- {k}：{v.get('message', '')}" + (f" 建议：{v['suggestion']}" if v.get("suggestion") else ""))
    if greens:
        lines.append("")
        lines.append("【绿色】" + "、".join(greens))
    if not reds and not yellows:
        lines.append("所有诊断检验均为绿色，未发现需要处理的问题。")
    return "\n".join(lines)


__all__ = ["diagnose", "traffic_light_table", "diagnostic_summary_text", "protect_with_dk_companion", "DIAGNOSTIC_GLOSSARY", "TEST_ORDER"]
