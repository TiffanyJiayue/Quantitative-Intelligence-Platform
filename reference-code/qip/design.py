"""研究设计：把“研究问题 → Y → 核心 X → 控制变量 → 时间关系 → 方法”做成一等对象。

ResearchDesign 是流程里步骤 ②③ 的产物、④–⑦ 的输入：一键报告、界面、MCP、API 都读同一份设计。
- 聚焦模式：指定了核心变量，结论只针对核心变量，控制变量展示但不解读；
- 探索模式：没有核心变量，预设的候选因素并列呈现（每个系数都是“控制其余变量之后”的偏关联，估计对象各不相同）。
措辞上限（claim_cap）：只有“使用者确认过 + 指定了核心变量”的设计才允许写成条件关联；其余一律是探索性关联。
数字只来自统计引擎；这里只做设计的表示、校验、理由与持久化。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .core.result import Warning
from .i18n import t

# 用户关心的 5 类问题（流程路线）；与推荐引擎的键（qip.recommend.QUESTION_TYPES）的对应见 RECOMMEND_KEY
FLOW_QUESTIONS: dict[str, str] = {
    "describe": "数据发生了什么？",
    "association": "什么因素与结果有关？",
    "predict": "能不能预测？",
    "scenario": "改变某个因素会怎样？",
    "causal": "是否存在因果关系？",
}
STATUSES = ("preset", "proposed", "confirmed", "needs_review")
CLAIM_CAP_ZH = {"exploratory": "探索性关联", "association": "条件关联（不等于因果）"}

# 这些都是“数据源 / 字典级”的领域知识，由专业人员维护、可审计；按 WDI 列名给出，不进入模型逻辑。
DEV_STAGE_PROXIES = ("internet_users_pct", "urban_population_pct", "life_expectancy_years", "school_enrollment_secondary_pct", "energy_use_kg_oil_equiv_pc", "co2_per_capita_tons")
DEV_LEVEL_VARS = ("gdp_per_capita_usd",)
SECTOR_SHARES = ("industry_value_added_pct_gdp", "services_value_added_pct_gdp", "agriculture_value_added_pct_gdp", "manufacturing_value_added_pct_gdp")
LEVEL_OF_OUTCOME_VARS = ("gdp_current_usd", "gdp_per_capita_usd")
# (原因变量, 渠道变量, 说明)：核心变量与控制变量同时出现这样的一对时，控制变量可能是中介渠道
KNOWN_PATHWAYS: list[tuple[str, str, str]] = [
    ("fdi_net_inflows_pct_gdp", "gross_capital_formation_pct_gdp", "FDI 常经由国内投资发挥作用"),
    ("trade_pct_gdp", "gross_capital_formation_pct_gdp", "对外开放可能经由投资与技术引进影响增长"),
]

# 这些规则只用于提示“变量在当前研究问题里可能扮演什么角色”，不自动把变量放入模型。
# 它们是可审计的领域规则，不读取相关系数、p 值或模型结果。
GDP_CYCLE_RESPONSE_VARS = {
    "unemployment_pct": "失业率既反映宏观状态，也可能随经济增长变化；同期控制尤其需要谨慎",
}
GDP_REVERSE_RELATION_VARS = {
    "fdi_net_inflows_pct_gdp": "FDI 可能影响增长，也可能因为增长前景较好而流入",
    "gross_capital_formation_pct_gdp": "投资可能影响增长，也可能响应增长预期和当期需求",
    "domestic_credit_private_pct_gdp": "信贷可能支持增长，也可能随经济活动扩张而增加",
}
GDP_GROWTH_CONTROL_CANDIDATES = {
    "inflation_cpi_pct": "通胀可代表宏观稳定环境，并可能同时关联资本流动、投资行为和经济增长",
    "population_growth_pct": "人口变化可能同时影响劳动力、需求和总量增长；若 Y 改为人均结果，其角色需要重新判断",
}


@dataclass(frozen=True)
class VariableRoleSuggestion:
    """一个变量在指定 Y / 核心 X / 时间关系下的角色提示。"""

    variable: str
    role: str
    reason: str
    timing: str = ""
    selectable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchDesign:
    data_hash: str = ""
    question_type: str = "association"
    question_text: str = ""
    outcome: str = ""
    core: list[str] = field(default_factory=list)
    controls: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)  # 预设的候选因素；core 为空时它们是并列的探索性解释变量
    lags: dict[str, int] = field(default_factory=dict)  # 变量 → 滞后期（缺省取 default_lag；0 = 同期）
    default_lag: int = 1
    period: Optional[list[Any]] = None
    entity: Optional[str] = None
    time: Optional[str] = None
    rationale: dict[str, str] = field(default_factory=dict)  # 变量 → 为什么纳入
    excluded: dict[str, str] = field(default_factory=dict)  # 变量 → 为什么没纳入
    status: str = "preset"  # preset | proposed | confirmed | needs_review
    source: str = "rule"  # catalog | rule | user | api
    note: str = ""
    context_signature: str = ""  # Profile/Schema semantic snapshot at confirmation
    context_key: str = ""  # Source/sheet/content scope; data_hash remains content-only.

    def __post_init__(self) -> None:
        # 界面（滑块 / pandas）传来的年份可能是 numpy 整数：统一成原生类型，签名与 JSON 才不会出错
        if self.period is not None:
            self.period = [v.item() if hasattr(v, "item") else v for v in self.period]
        self.lags = {str(k): int(v) for k, v in (self.lags or {}).items()}

    # ------------------------------------------------------------------ 派生
    @property
    def x(self) -> list[str]:
        """进入模型的解释变量：有核心变量时 = 核心 + 控制，否则 = 预设候选。"""
        base = (list(self.core) + [c for c in self.controls if c not in self.core]) if self.core else list(self.candidates)
        return list(dict.fromkeys(base))

    @property
    def mode(self) -> str:
        return "focused" if self.core else "exploratory"

    @property
    def claim_cap(self) -> str:
        return "association" if (self.status == "confirmed" and self.core) else "exploratory"

    def lag_for(self, var: str) -> int:
        if not self.time:
            return 0
        return int(self.lags.get(var, self.default_lag))

    def lag_map(self) -> dict[str, int]:
        return {v: self.lag_for(v) for v in self.x}

    def signature(self) -> str:
        """稳定签名：用于缓存键（变量集合、滞后、样本期、状态相同则相同）。"""
        key = {"y": self.outcome, "core": sorted(self.core), "controls": sorted(self.controls), "cand": sorted(self.candidates) if not self.core else [],
               "lags": {k: int(v) for k, v in sorted(self.lags.items())}, "lag": int(self.default_lag), "period": list(self.period) if self.period else None,
               "status": self.status, "q": self.question_type}
        return hashlib.sha1(json.dumps(key, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:10]

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["x"] = self.x
        d["mode"] = self.mode
        d["claim_cap"] = self.claim_cap
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResearchDesign":
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in names}
        clean["lags"] = {str(k): int(v) for k, v in (clean.get("lags") or {}).items()}
        return cls(**clean)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, s: str) -> "ResearchDesign":
        return cls.from_dict(json.loads(s))

    # ------------------------------------------------------------------ 展示
    def lag_text(self) -> str:
        from .i18n import t
        from .data.dictionary import label

        if not self.time:
            return t("没有时间维度")
        lags = self.lag_map()
        vals = set(lags.values())
        if len(vals) <= 1:
            n = next(iter(vals)) if vals else int(self.default_lag)
            return t("全部同期 X(t)") if n == 0 else t("全部滞后 {n} 期 X(t−{n})", n=n)
        return "；".join(f"{label(v)}：" + (t("同期") if n == 0 else t("滞后 {n} 期", n=n)) for v, n in lags.items())

    def table(self) -> pd.DataFrame:
        """设计表（报告 / 界面共用）：两列 项目 / 内容。"""
        from .data.dictionary import label
        from .i18n import t

        names = lambda cols: "、".join(label(c) for c in cols)  # noqa: E731
        if self.core:
            core_txt = names(self.core)
        else:
            core_txt = t("未指定（探索模式：{n} 个候选因素并列）", n=len(self.candidates))
        rows = [
            (t("研究问题"), self.question_text or t(FLOW_QUESTIONS.get(self.question_type, ""))),
            (t("结果变量 Y"), label(self.outcome) if self.outcome else "—"),
            (t("核心 X"), core_txt),
            (t("控制变量") if self.core else t("候选因素（并列）"), names(self.controls if self.core else self.candidates) or t("无")),
            (t("时间关系"), self.lag_text()),
            (t("样本期"), f"{self.period[0]}–{self.period[1]}" if self.period else t("全部")),
            (t("设计状态"), t("已确认") if self.status == "confirmed" else t("需要复核") if self.status == "needs_review" else t("待研究者确认") if self.status == "proposed" else t("预设（未经确认）")),
            (t("结论措辞上限"), t(CLAIM_CAP_ZH[self.claim_cap])),
        ]
        return pd.DataFrame(rows, columns=[t("项目"), t("内容")])


# ---------------------------------------------------------------------- 预设与排除原因

def _fallback_rationale(col: str) -> str:
    from .data.dictionary import label, meaning

    m = meaning(col)
    return (m + "；" if m else label(col) + "：") + "这是数据源预设的候选指标，未经具体研究问题论证。"


def explain_exclusions(df: pd.DataFrame, profile: Any, design: ResearchDesign) -> dict[str, str]:
    """未进入设计的每一列，说明原因（实体 / 时间 / 名称列、非数值、缺失高、GDP 构成项、与已选指标重复……）。"""
    from .ladder import GDP_TARGET_HINTS, NATIONAL_ACCOUNT_SHARES

    selected = {design.outcome, *design.x}
    sel_num = [c for c in design.x if c in df.columns]
    gdp_y = any(h in (design.outcome or "").lower() for h in GDP_TARGET_HINTS)
    numeric = set(profile.numeric)
    out: dict[str, str] = {}
    for c in df.columns:
        if c in selected:
            continue
        if c == profile.entity:
            out[c] = "用于区分研究对象，不作为数值解释变量"
        elif c == profile.time:
            out[c] = "用于表示时间，不作为普通解释变量"
        elif c == getattr(profile, "entity_name", None):
            out[c] = "用于显示研究对象名称"
        elif c not in numeric:
            out[c] = "不是可直接进入线性模型的数值指标"
        elif float(df[c].isna().mean()) > 0.20:
            out[c] = f"缺失比例较高（{float(df[c].isna().mean()):.0%}），暂未推荐进入模型"
        elif gdp_y and c in NATIONAL_ACCOUNT_SHARES:
            out[c] = "GDP 支出构成项：与 GDP 增长之间存在会计恒等式（GDP = C + I + G + NX），同时放进模型会混入机械关系"
        elif gdp_y and c in LEVEL_OF_OUTCOME_VARS:
            out[c] = "与结果变量的经济定义较接近；若要控制发展水平，请有意识地加入（并考虑用滞后值）"
        elif c in SECTOR_SHARES and any(s in SECTOR_SHARES for s in sel_num):
            out[c] = "产业增加值占比互相构成（三大产业合计约 100%，制造业属于工业），同时使用会造成共线"
        else:
            repeated = False
            for s in sel_num:
                pair = df[[c, s]].corr(numeric_only=True)
                if pair.shape == (2, 2) and abs(float(pair.iloc[0, 1])) >= 0.95:
                    repeated = True
                    break
            out[c] = "与已选指标高度重复（|相关| ≥ 0.95），暂不同时使用" if repeated else "当前未选择；仍可根据研究问题加入"
    return out


def assess_variable_roles(df: pd.DataFrame, profile: Any, design: ResearchDesign) -> list[VariableRoleSuggestion]:
    """基于研究语义而非统计结果，为尚未担任 Y / 核心 X 的字段给出角色建议。

    判定顺序是：字段职责与定义重叠 → 已知中介路径 → 可能的反向关系 / 时间问题 →
    与 Y、核心 X 可能共享背景因素的候选控制 → 未使用。缺失率只作为补充说明，
    不会因为“缺失少”或“相关性高”就把变量推荐为控制变量。
    """
    from .data.dictionary import label
    from .ladder import GDP_TARGET_HINTS, NATIONAL_ACCOUNT_SHARES

    y = design.outcome or ""
    core = set(design.core)
    numeric = set(profile.numeric)
    gdp_y = any(h in y.lower() for h in GDP_TARGET_HINTS)
    selected_sector = [c for c in core if c in SECTOR_SHARES]
    out: list[VariableRoleSuggestion] = []
    for c in df.columns:
        if c == y or c in core:
            continue
        missing = float(df[c].isna().mean())
        missing_note = f"；该字段缺失率为 {missing:.0%}" if missing > 0.10 else ""
        lag = design.lag_for(c)
        timing = ("当前按同期值考虑，需要确认是否存在同步变化或反向关系" if design.time and lag == 0
                  else f"当前按滞后 {lag} 期考虑，时间先后仍不等于因果" if design.time
                  else "数据没有时间维度，无法利用时间先后来区分关系")

        if c == profile.entity:
            out.append(VariableRoleSuggestion(c, "不建议直接使用", "这是研究对象标识，用于区分实体，不是经济指标", "", False))
            continue
        if c == profile.time:
            out.append(VariableRoleSuggestion(c, "不建议直接使用", "这是时间字段，用于排序和时间效应，不作为普通解释变量", "", False))
            continue
        if c == getattr(profile, "entity_name", None):
            out.append(VariableRoleSuggestion(c, "不建议直接使用", "这是研究对象名称，只用于显示", "", False))
            continue
        if c not in numeric:
            out.append(VariableRoleSuggestion(c, "不建议直接使用", "当前不是可以直接进入数值模型的指标", "", False))
            continue

        pathway = next(((a, note) for a, b, note in KNOWN_PATHWAYS if a in core and b == c), None)
        if pathway:
            a, note = pathway
            out.append(VariableRoleSuggestion(c, "可能是中介变量", f"{note}；如果控制 {label(c)}，研究的是“{label(c)} 不变时 {label(a)} 与 {label(y)} 的关系”，会排除这条渠道{missing_note}", timing))
        elif gdp_y and c in DEV_LEVEL_VARS and any(x in DEV_STAGE_PROXIES for x in core):
            out.append(VariableRoleSuggestion(c, "候选控制变量", f"初始发展水平可能同时与教育、城市化等发展指标和后续经济增长有关；增长研究通常优先考虑初始值或滞后值，而不是当期水平{missing_note}", "优先考虑样本初期值或较早一期；不要自动使用同期值"))
        elif gdp_y and c in LEVEL_OF_OUTCOME_VARS:
            out.append(VariableRoleSuggestion(c, "不建议直接使用", f"与 {label(y)} 的经济定义过近；若研究增长收敛，应明确使用初始值或滞后值，而不是直接放入当期水平{missing_note}", timing))
        elif gdp_y and c in NATIONAL_ACCOUNT_SHARES:
            out.append(VariableRoleSuggestion(c, "不建议直接使用", f"这是 GDP 支出构成项，与 {label(y)} 存在会计联系；直接使用可能把机械关系误当成经济关系{missing_note}", timing))
        elif c in SECTOR_SHARES and selected_sector:
            out.append(VariableRoleSuggestion(c, "不建议直接使用", f"与已选产业占比 {label(selected_sector[0])} 相互构成或嵌套，同时使用容易造成重复控制{missing_note}", timing))
        elif gdp_y and c in GDP_REVERSE_RELATION_VARS:
            out.append(VariableRoleSuggestion(c, "可能是结果/反向关系变量", f"{GDP_REVERSE_RELATION_VARS[c]}；是否将其作为控制变量取决于你想估计总体关系还是排除这条同步变化{missing_note}", timing))
        elif gdp_y and c in GDP_CYCLE_RESPONSE_VARS:
            out.append(VariableRoleSuggestion(c, "时间关系需确认", f"{GDP_CYCLE_RESPONSE_VARS[c]}；请明确使用同期值还是较早时期的值{missing_note}", timing))
        elif gdp_y and c in GDP_GROWTH_CONTROL_CANDIDATES:
            out.append(VariableRoleSuggestion(c, "候选控制变量", GDP_GROWTH_CONTROL_CANDIDATES[c] + "；是否纳入仍取决于当前核心 X 和研究问题" + missing_note, timing))
        else:
            out.append(VariableRoleSuggestion(c, "未使用", f"目前没有基于当前 Y、核心 X 和已知经济路径的充分理由自动建议控制；可根据具体理论手动加入{missing_note}", timing))

    priority = {"可能是中介变量": 0, "可能是结果/反向关系变量": 1, "时间关系需确认": 2, "候选控制变量": 3, "不建议直接使用": 4, "未使用": 5}
    return sorted(out, key=lambda r: (priority.get(r.role, 9), label(r.variable)))


def design_from_profile(profile: Any, df: Optional[pd.DataFrame] = None, schema: Any = None, question_type: str = "association") -> ResearchDesign:
    """预设设计：候选因素 = 画像的 regressors，滞后 / 样本期取自画像（数据源提示）；理由来自 catalog，没有则退回字典释义。"""
    panel = bool(profile.entity and profile.time)
    cand = [c for c in profile.regressors if c != profile.target and (df is None or c in df.columns)]
    default_lag = int(profile.lag) if profile.lag is not None else (1 if panel else 0)
    has_catalog = bool(getattr(profile, "design_rationale", None))
    d = ResearchDesign(
        data_hash=profile.data_hash,
        context_key=getattr(profile, "context_key", ""),
        question_type=question_type,
        question_text=profile.question or "",
        outcome=profile.target or "",
        candidates=cand,
        default_lag=default_lag if profile.time else 0,
        period=list(profile.period) if profile.period else None,
        entity=profile.entity,
        time=profile.time,
        rationale={c: (profile.design_rationale.get(c) if has_catalog else None) or _fallback_rationale(c) for c in cand},
        status="preset",
        source="catalog" if has_catalog else "rule",
        note=(getattr(profile, "design_note", "") or "系统预设：数据源提示 / 规则选出的候选指标并列放入模型，未经具体研究问题论证。"),
        context_signature=design_context_signature(profile, schema),
    )
    if df is not None:
        d.excluded = explain_exclusions(df, profile, d)
    return d


def design_context_signature(profile: Any, schema: Any = None) -> str:
    """Fingerprint the semantic and structural facts a design was based on.

    Timestamps and display summaries are excluded; actual field meanings,
    roles and normalized structure are included. No dataframe is modified.
    """
    structure = getattr(schema, "structure", None)
    payload = {
        "profile": {
            "entity": profile.entity, "entity_name": profile.entity_name, "time": profile.time,
            "target": profile.target, "treatment": profile.treatment,
            "columns": {
                name: {
                    "role": col.role, "label_zh": col.label_zh, "label_en": col.label_en,
                    "label_es": col.label_es, "unit": col.unit, "description": col.description,
                    "dtype": col.dtype, "measurement_type": col.measurement_type,
                    "semantic_role": col.semantic_role,
                }
                for name, col in sorted(profile.columns.items())
            },
        },
        "structure": None if structure is None else {
            "primary_kind": structure.primary_kind,
            "observation_unit": structure.observation_unit,
            "record_id": structure.record_id,
            "repeated_entity": structure.repeated_entity,
            "time_index": structure.time_index,
            "time_attributes": sorted(structure.time_attributes),
            "group_fields": sorted(structure.group_fields),
            "repeated_observation_status": structure.repeated_observation_status,
        },
        "schema": None if schema is None else {
            "entity": schema.entity, "time": schema.time, "entity_label": schema.entity_label,
            "columns": {col.name: {"dtype": col.dtype, "role": col.role} for col in schema.columns},
            "panel": {
                "is_panel": schema.panel.is_panel, "balanced": schema.panel.balanced,
                "n_entities": schema.panel.n_entities, "n_periods": schema.panel.n_periods,
                "duplicated_keys": schema.panel.duplicated_keys,
            },
        },
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def review_design_context(design: ResearchDesign, profile: Any, schema: Any) -> ResearchDesign:
    """Preserve the user's specification while withholding stale confirmation."""
    if design.status != "confirmed":
        return design
    current = design_context_signature(profile, schema)
    if design.data_hash != profile.data_hash or not design.context_signature or design.context_signature != current:
        return replace(design, status="needs_review")
    return design


# ---------------------------------------------------------------------- 校验

def validate_design(design: ResearchDesign, df: pd.DataFrame, profile: Any = None) -> list[Warning]:
    """设计层面的提示：硬错误（红）、会改变所研究问题的设定（黄）、探索 / 预设状态（黄）。"""
    from .data.dictionary import label
    from .ladder import GDP_TARGET_HINTS, NATIONAL_ACCOUNT_SHARES

    ws: list[Warning] = []
    nm = lambda cols: "、".join(label(c) for c in cols)  # noqa: E731
    numeric = set(profile.numeric) if profile is not None else {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    x = design.x
    if not design.outcome or design.outcome not in df.columns:
        ws.append(Warning("red", "DESIGN_NO_OUTCOME", "尚未选择结果变量 Y（或该列不在数据里）", "先选择想解释的结果"))
    elif design.outcome not in numeric:
        ws.append(Warning("red", "DESIGN_OUTCOME_NOT_NUMERIC", f"结果变量 {label(design.outcome)} 不是数值型：目前只支持数值型连续结果", "分类 / 生存类结果暂不支持"))
    if design.outcome and design.outcome in x:
        ws.append(Warning("red", "DESIGN_OUTCOME_IN_X", "结果变量同时出现在解释变量里", "从核心 / 控制 / 候选中去掉它"))
    overlap = [c for c in design.core if c in design.controls]
    if overlap:
        ws.append(Warning("red", "DESIGN_CORE_OVERLAP", f"{nm(overlap)} 同时是核心变量和控制变量", "一个变量只能担任一个角色"))
    unknown = [c for c in x if c not in df.columns]
    if unknown:
        ws.append(Warning("red", "DESIGN_UNKNOWN_VARIABLE", f"数据里没有这些列：{'、'.join(unknown)}", "更换变量或更换数据源"))
    nonnum = [c for c in x if c in df.columns and c not in numeric]
    if nonnum:
        ws.append(Warning("red", "DESIGN_NOT_NUMERIC", f"以下变量不是数值型：{nm(nonnum)}", "分类变量需要先编码或剔除"))
    if len(design.core) > 2:
        ws.append(Warning("yellow", "DESIGN_MANY_CORE", f"核心变量有 {len(design.core)} 个：核心应是你真正想研究的 1–2 个因素", "把其余的放到控制变量或去掉"))
    if not design.core:
        ws.append(Warning("yellow", "DESIGN_EXPLORATORY", f"未指定核心变量：{len(x)} 个候选因素并列呈现，每个系数是控制其余变量后的偏关联，估计对象各不相同", "指定核心变量并确认设计后，结论才不再是探索性的"))
    if design.status == "preset":
        ws.append(Warning("yellow", "DESIGN_PRESET", "这是系统预设设计、未经确认：结论措辞封顶为“探索性关联”", "在“研究设计”里指定核心变量与控制变量并确认"))
    elif design.status == "proposed":
        ws.append(Warning("yellow", "DESIGN_PROPOSED", "这是 API 提交的设计草案，尚未经研究者明确确认：结论措辞封顶为“探索性关联”", "请研究者在“研究设计”里核对并确认"))
    elif design.status == "needs_review":
        ws.append(Warning("yellow", "DESIGN_NEEDS_REVIEW", "字段画像或数据结构已变化，原确认设计需要重新核对：结论措辞封顶为“探索性关联”", "请研究者在“研究设计”里核对并重新确认"))
    gdp_y = any(h in (design.outcome or "").lower() for h in GDP_TARGET_HINTS)
    shares = [c for c in x if c in NATIONAL_ACCOUNT_SHARES and c != "gross_capital_formation_pct_gdp"]
    if gdp_y and shares:
        ws.append(Warning("yellow", "DESIGN_ACCOUNTING_IDENTITY", f"Y 是 GDP 增长，而解释变量含 GDP 构成项占比：{nm(shares)}。GDP = C + I + G + NX 会让“其他份额不变时改变某一份额”成为不现实的问题", "只保留与问题直接相关的一项，或改用其他结果变量"))
    if design.time:
        same = [c for c in x if design.lag_for(c) == 0]
        if same:
            ws.append(Warning("yellow", "DESIGN_NO_LAG", f"以下变量使用同期值：{nm(same)}。同步决定与反向因果的风险更高", "滞后只定义时间先后，不能证明因果；是否滞后要看变量的经济含义"))
    if design.core and not design.controls:
        ws.append(Warning("yellow", "DESIGN_NO_CONTROLS", "没有控制变量：遗漏变量的风险较大", "考虑加入少量与核心变量和结果都有关的控制"))
    if len(x) > 8:
        ws.append(Warning("yellow", "DESIGN_MANY_VARIABLES", f"解释变量 {len(x)} 个，偏多", "先用少量含义清晰的变量打通基准模型"))
    # 已知渠道：控制变量可能是核心变量的中介
    for a, b, note in KNOWN_PATHWAYS:
        if design.core and a in design.core and b in design.controls:
            ws.append(Warning("yellow", "DESIGN_MEDIATOR", f"{label(b)} 可能是 {label(a)} 的中介渠道（{note}）：把它当控制变量，估计的是“{label(b)} 不变时 {label(a)} 的关联”，会把这条渠道控制掉", "若想看总体关联，请不要同时控制它"))
        elif not design.core and a in x and b in x:
            ws.append(Warning("yellow", "DESIGN_PATHWAY", f"{label(a)} 与 {label(b)} 同时入模：{note}。{label(a)} 的系数是“{label(b)} 不变时”的偏关联", "解读时留意估计对象的差别"))
    # 发展阶段代理：增长研究通常控制发展水平（条件收敛）
    proxies = [c for c in (design.core if design.core else x) if c in DEV_STAGE_PROXIES]
    has_level = any(c in x for c in DEV_LEVEL_VARS)
    level_col = next((c for c in DEV_LEVEL_VARS if c in df.columns), None)
    if gdp_y and proxies and not has_level and level_col:
        ws.append(Warning("yellow", "DESIGN_DEV_STAGE", f"{nm(proxies)} 与发展水平高度相关，可能只是在代理发展阶段，而不是它本身的作用。增长研究通常把初期发展水平（如 {label(level_col)}，取滞后值）作为控制变量（条件收敛）", f"考虑把 {label(level_col)} 加入控制"))
    nested = [c for c in x if c in SECTOR_SHARES]
    if len(nested) >= 2:
        ws.append(Warning("yellow", "DESIGN_NESTED_SHARES", f"产业占比 {nm(nested)} 互相构成（三大产业合计约 100%，制造业属于工业）", "只保留其中一个"))
    hi = [c for c in x if c in df.columns and float(df[c].isna().mean()) > 0.30]
    if hi:
        ws.append(Warning("yellow", "DESIGN_HIGH_MISSING", f"缺失率超过 30%：{nm(hi)}，complete-case 会损失样本", "考虑换用覆盖更好的代理变量"))
    return ws


# ---------------------------------------------------------------------- 方法推荐

RECOMMEND_KEY = {"describe": "association", "association": "association", "predict": "prediction", "scenario": "scenario", "causal": "causal"}


@dataclass
class MethodRecommendation:
    structure: str  # panel | cross_section | time_series
    structure_text: str
    primary: str  # 注册表模型名（panel_twfe / ols / xgboost / did ……）
    primary_text: str
    reasons: list[str] = field(default_factory=list)
    tests: dict[str, Any] = field(default_factory=dict)  # 效应存在性 F 检验（面板且给了数据时）
    alternatives: list[dict[str, str]] = field(default_factory=list)  # {"method", "why_not"}
    assumptions: list[str] = field(default_factory=list)
    inference: dict[str, Any] = field(default_factory=dict)  # {"se", "text", "n_clusters", "note", "check"}
    risks: list[Warning] = field(default_factory=list)
    path: list[str] = field(default_factory=list)
    interpretation: str = ""
    route: dict[str, Any] = field(default_factory=dict)  # 路线注册表里这一（结构 × 问题）的支持情况
    capability: dict[str, Any] = field(default_factory=dict)  # Recognized / Recommended / Configurable / Runnable / Tested

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["risks"] = [w.to_dict() for w in self.risks]
        return d

    def to_markdown(self) -> str:
        from .i18n import t

        out = [f"**{t('数据结构')}**：{self.structure_text}", f"**{t('推荐方法')}**：{self.primary_text}", ""]
        if self.reasons:
            out += [f"**{t('为什么')}**"] + [f"- {r}" for r in self.reasons] + [""]
        if self.inference.get("text"):
            out += [f"**{t('标准误')}**：{self.inference['text']}" + (f"（{self.inference['note']}）" if self.inference.get("note") else "") + (f"；{self.inference['check']}" if self.inference.get("check") else ""), ""]
        if self.tests:
            out += [f"**{t('运行后诊断：当前模型设定是否得到支持？')}**"]
            ent = self.tests.get("entity_effects")
            tim = self.tests.get("time_effects")
            if ent:
                out.append(f"- {t('实体效应检验')}：F({ent['df1']}, {ent['df2']}) = {ent['F']:.2f}，p {_pfmt(float(ent['p']))}")
            if tim:
                out.append(f"- {t('时间效应检验')}：F({tim['df1']}, {tim['df2']}) = {tim['F']:.2f}，p {_pfmt(float(tim['p']))}")
            out += [t("这些结果来自模型运行之后，用于检查当前 specification，不是运行前选择模型的理由。"), ""]
        if self.alternatives:
            out += [f"**{t('为什么不用其他方法')}**"] + [f"- {a['method']}：{a['why_not']}" for a in self.alternatives] + [""]
        if self.assumptions:
            out += [f"**{t('需要的假设')}**"] + [f"- {a}" for a in self.assumptions]
        return "\n".join(out).rstrip()


def structure_of(schema: Any) -> tuple[str, str]:
    """数据结构识别：面板 / 时间序列 / 横截面，以及给用户看的一句话。"""
    from .data.dictionary import label

    structure = getattr(schema, "structure", None)
    kind = getattr(structure, "primary_kind", None)
    p = schema.panel
    if kind == "panel" or (kind is None and p.is_panel):
        return "panel", f"面板数据：{label(p.entity)} × {label(p.time)}（{p.n_entities} 个实体、{p.n_periods} 期，{'平衡' if p.balanced else '非平衡'}）"
    if kind == "time_series" or (kind is None and schema.time):
        return "time_series", t("时间序列数据：按时间排列，但没有识别出重复出现的研究对象")
    if kind in {"grouped", "repeated_measures", "transaction_event"}:
        labels = {
            "grouped": t("分组数据：记录具有可用于分组比较的层级或类别属性"),
            "repeated_measures": t("重复测量数据：同一研究对象存在多次观察，但尚未确认正式时间索引"),
            "transaction_event": t("交易 / 事件数据：每行代表一次独立事件或交易记录"),
        }
        # Existing routes do not yet define separate model families for these
        # structures.  Preserve the legacy cross-section route while exposing
        # the richer normalized description to the UI.
        return "cross_section", labels[kind]
    return "cross_section", t("横截面数据：每个研究对象主要在一个时期被观察")


def _pfmt(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _effect_sentence(name: str, res: Optional[dict[str, Any]], reject: str, keep: str) -> Optional[str]:
    if not res:
        return None
    return f"{name}：F({res['df1']}, {res['df2']}) = {res['F']:.2f}，p {_pfmt(res['p'])}——" + (reject if res["p"] < 0.05 else keep)


def recommend_method(schema: Any, design: ResearchDesign, df: Optional[pd.DataFrame] = None, *, run_tests: bool = False, tests: Optional[dict[str, Any]] = None, profile: Any = None, prediction_horizon: int | None = None) -> MethodRecommendation:
    """根据研究问题与数据结构给出运行前建议；默认不运行任何事后统计检验。

    ``tests`` 只接收模型运行后已经得到的诊断结果，供报告层保存；它们不参与运行前的
    推荐理由，也不会被用来把某一 specification 预先描述为“已经得到支持”。
    """
    from .recommend import recommend as _recommend

    from .routes import route_for

    structure, structure_text = structure_of(schema)
    qt = design.question_type if design.question_type in FLOW_QUESTIONS else "association"
    n_x = len(design.x)
    key = RECOMMEND_KEY[qt]
    if structure == "panel" and qt == "association":
        key = "heterogeneity"
    rec = None
    prediction_workflow = None
    if qt == "predict" and df is not None and design.outcome in df:
        from .prediction.recommend import recommend_prediction_for_dataset

        prediction_workflow = recommend_prediction_for_dataset(
            df, design.outcome, schema, profile, predictors=design.x or None,
            prediction_horizon=prediction_horizon,
        )
    if qt != "describe":
        try:
            from .recommend import outcome_metadata_from_profile

            outcome_series = df[design.outcome] if qt == "association" and df is not None and design.outcome in df else None
            rec = _recommend(schema, key, target=design.outcome or None, n_regressors=n_x,
                             has_treatment=bool(qt == "causal" and design.core), outcome=outcome_series,
                             outcome_metadata=outcome_metadata_from_profile(profile, design.outcome) if outcome_series is not None else None,
                             prediction_recommendation=prediction_workflow)
        except Exception:  # noqa: BLE001 —— 推荐引擎的规则不覆盖时，仍给出基本说明
            rec = None
    m = MethodRecommendation(structure=structure, structure_text=structure_text, primary="descriptive", primary_text=t("描述统计与趋势"),
                             risks=list(rec.risks) if rec else [], path=list(rec.path) if rec else [], interpretation=rec.interpretation if rec else t("只描述，不涉及模型假设。"))

    m.route = route_for(structure, qt).to_dict()
    if qt == "describe":
        m.reasons = [t("先弄清数据发生了什么：分布、趋势、缺失与异常；这一步不依赖模型假设。")]
        return m

    if qt == "association" and df is not None and design.outcome in df:
        from .association import BASIC_ASSOCIATION_FAMILIES
        from .recommend import outcome_metadata_from_profile, recommend_baseline_model

        baseline = recommend_baseline_model(
            research_goal="association", outcome=df[design.outcome],
            outcome_metadata=outcome_metadata_from_profile(profile, design.outcome),
            data_structure=structure,
            time_structure={"field": schema.time} if schema.time else None,
            repeated_entities=bool(schema.panel.is_panel),
        )
        family = baseline.baseline_model_family
        needs_confirmation = baseline.outcome_type_status == "needs_confirmation"
        panel_ladder = structure == "panel" and family == "linear_regression" and not needs_confirmation
        runnable_basic = family in BASIC_ASSOCIATION_FAMILIES
        m.capability = {
            "recognized": True,
            "recommended": not needs_confirmation,
            "configurable": runnable_basic,
            "runnable": runnable_basic,
            "tested": runnable_basic and structure != "time_series",
            "workflow": "panel_model_ladder" if panel_ladder else "basic_association_only" if runnable_basic else "candidate_only",
            "outcome_type": baseline.outcome_type,
            "outcome_type_status": baseline.outcome_type_status,
            "outcome_type_evidence": baseline.outcome_type_evidence,
        }
        if not panel_ladder:
            m.primary = family
            m.primary_text = {
                "linear_regression": t("普通线性回归（OLS）+ 异方差稳健标准误（HC1）"),
                "logistic_regression": t("逻辑回归（Logistic，基础关联模型）"),
                "poisson_regression": t("泊松回归（Poisson，基础关联模型）"),
            }.get(family, t("仅为方法候选，当前关联运行器未接通"))
            m.path = ["descriptive"] + ([family] if runnable_basic else [])
            m.reasons = [structure_text + "。", t(baseline.recommendation_reason)]
            if needs_confirmation or "outcome_type_needs_confirmation" in baseline.warnings:
                m.reasons.append(t("结果变量类型仍需研究者核对；方法只是候选，不是已确认设定。"))
            if not runnable_basic:
                m.reasons.append(t("当前关联运行器未接通该模型；识别和推荐不等于可配置或可运行。"))
            if structure == "panel":
                m.reasons.append(t("这是基础关联模型，不包含实体或时间固定效应；重复观察的依赖结构需要单独核对。"))
                m.inference = {"se": "clustered", "text": t("按实体聚类是可配置的推断选项，但不能代替固定效应或验证识别假设。"), "n_clusters": schema.panel.n_entities, "note": "", "check": ""}
            elif structure == "time_series":
                m.reasons.append(t("仅有基础关联回归；HAC 可配置，但趋势、非平稳性和其他时序依赖尚需核对。"))
                m.inference = {"se": "HAC", "text": t("HAC 是可配置的推断选项，不代表时间序列模型及其假设已得到验证。"), "n_clusters": None, "note": "", "check": ""}
            else:
                m.inference = {"se": "HC1", "text": t("异方差稳健标准误：允许不同观察的误差波动程度不同。"), "n_clusters": None, "note": "", "check": ""}
            return m
        m.path = ["descriptive", "correlation", "pooled", "panel_fe", "panel_twfe"]

    if qt in ("association", "scenario"):
        if structure == "panel":
            p = schema.panel
            tests = dict(tests) if tests else {}
            if not tests and run_tests and df is not None and design.x and design.outcome and design.entity and design.time:
                from .ladder import prepare, spec_from_design
                from .panel.effects import effects_tests

                try:
                    data, xs = prepare(spec_from_design(design), df)
                    tests = effects_tests(data, y=design.outcome, x=xs, entity=design.entity, time=design.time) or {}
                except Exception:  # noqa: BLE001 —— 设计不完整 / 共线时不提供检验依据
                    tests = {}
            m.primary, m.primary_text = "panel_twfe", t("双向固定效应模型（TWFE）")
            m.tests = tests
            m.reasons = [
                t("同一研究对象在多个时期被重复观察，因此建议考虑实体固定效应，减少对象长期不变特点造成的干扰。"),
                t("数据跨越多个时期，因此建议考虑时间固定效应，控制同一时期所有对象共同经历的冲击。"),
                t("这是根据数据结构提出的运行前建议，不是模型已经通过检验的结论。"),
            ]
            m.alternatives = [
                {"method": "Pooled OLS", "why_not": t("把所有记录混在一起，不能控制同一对象长期不变的特点。")},
                {"method": t("个体固定效应（FE）"), "why_not": t("只控制对象差异，没有控制各时期共同冲击；可作为运行后的对照 specification。")},
                {"method": t("随机效应（RE）"), "why_not": t("需要假设对象自身特点与解释变量无关；该假设要在运行后结合 Hausman / Mundlak 等诊断判断。")},
            ]
            m.assumptions = [t("严格外生性：解释变量与各期误差无关（滞后只定义时间先后，不能证明）"), t("关系近似线性、可加"), t("实体效应与时间效应可加"), t("实体之间除共同冲击外的相互影响（溢出）没有被建模")]
            n = p.n_entities
            m.inference = {"se": "clustered", "text": t("按实体聚类：同一实体被重复观察，误差可能在实体内部相关；不聚类会低估不确定性。"), "n_clusters": n,
                           "note": (t("聚类数 {n}（≥ 40 左右较可靠）", n=n) if n >= 40 else t("聚类数 {n} 偏少（< 40）：聚类标准误可能偏小，结果需谨慎（wild cluster bootstrap 目前未实现）", n=n)),
                           "check": t("横截面相关由运行后的 Driscoll–Kraay 复核处理")}
        else:
            m.primary, m.primary_text = "ols", t("普通线性回归（OLS）+ 异方差稳健标准误（HC1）")
            m.reasons = [structure_text + "。", t("没有识别出面板结构，实体固定效应不可用，先从线性关系开始。")]
            if structure == "time_series":
                m.reasons.append(t("时间序列目前只支持描述与单位根（ADF）检验，没有预测类模型；回归结果要留意自相关与伪回归。"))
            m.alternatives = [{"method": "Ridge / Lasso", "why_not": t("解释变量不多时不必正则化；变量很多、共线严重时再考虑") if n_x < 8 else t("变量较多时可考虑，用于压缩共线")}]
            m.assumptions = [t("关系近似线性、可加"), t("没有遗漏的混杂变量"), t("各观察彼此独立")]
            m.inference = {"se": "HC1", "text": t("异方差稳健标准误：允许不同观察的误差波动程度不同。"), "n_clusters": None, "note": "", "check": ""}
        if qt == "scenario":
            m.reasons.append(t("情景模拟是模型内的条件预测，不是政策因果效应；每个被改变量的可用程度受证据等级约束。"))
    elif qt == "predict":
        m.primary = prediction_workflow.statistical_baseline if prediction_workflow else "prediction_readiness"
        m.primary_text = t("预测任务基准：{model}", model=m.primary)
        m.capability = dict(rec.capability) if rec else {}
        m.reasons = list(rec.reasons) if rec else [t("先确认预测结果、预测距离与特征可用时间。")]
        m.reasons.append(t("预测模型需按任务结构进行样本外验证；预测重要性不等于因果效应。"))
        m.alternatives = [{"method": "XGBoost", "why_not": t("核心模型注册表中的独立专家拟合可用；当前 Prediction Workflow 未接通该候选。")}]
        m.assumptions = [t("预测只在数据生成过程稳定时有效"), t("预测时点之后才可获得的变量不能作为当时的特征。")]
        m.inference = {"se": "n/a", "text": t("预测不涉及系数的标准误；用样本外 R² / RMSE 评估。"), "n_clusters": None, "note": "", "check": ""}
    else:  # causal
        m.primary, m.primary_text = ("did", t("双重差分（DID）")) if structure == "panel" else ("regression_adjustment", t("回归调整（可再用 PSM / IPW / AIPW 对照）"))
        m.reasons = list(rec.reasons) if rec else []
        m.alternatives = [{"method": t("普通回归 / 固定效应"), "why_not": t("只能给条件关联，没有处理分配机制就不能称为因果")}]
        m.assumptions = [t("面板：平行趋势；横截面：给定可观测协变量后处理分配与结果无关（无未观测混杂）"), t("需要先定义处理变量与对照组")]
        m.inference = {"se": "按方法而定", "text": t("标准误随所选因果方法而定（DID 按实体聚类，匹配 / 加权类用影响函数或自助法）。"), "n_clusters": None, "note": "", "check": ""}
    return m


# ---------------------------------------------------------------------- 持久化

class DesignStore:
    """研究设计存储：<profiles.dir>/<data_hash>.design.json（与画像、清洗配置同目录）。"""

    SUFFIX = ".design.json"

    def __init__(self, root: Optional[Path] = None):
        if root is None:
            from .settings import settings

            root = settings.profiles_dir
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, data_hash: str) -> Path:
        return self.root / f"{data_hash}{self.SUFFIX}"

    def exists(self, data_hash: str) -> bool:
        return self.path(data_hash).exists()

    def save(self, design: ResearchDesign) -> Path:
        p = self.path(design.context_key or design.data_hash)
        p.write_text(design.to_json(), encoding="utf-8")
        return p

    def load(self, data_hash: str) -> Optional[ResearchDesign]:
        p = self.path(data_hash)
        if not p.exists():
            return None
        try:
            return ResearchDesign.from_json(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 —— 损坏的文件按“没有”处理，回到预设
            return None

    def delete(self, data_hash: str) -> None:
        p = self.path(data_hash)
        if p.exists():
            p.unlink()


__all__ = ["FLOW_QUESTIONS", "STATUSES", "CLAIM_CAP_ZH", "KNOWN_PATHWAYS", "VariableRoleSuggestion", "ResearchDesign", "design_context_signature", "review_design_context", "design_from_profile", "explain_exclusions", "assess_variable_roles", "validate_design", "MethodRecommendation", "structure_of", "recommend_method", "DesignStore"]
