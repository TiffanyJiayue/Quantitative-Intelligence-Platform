"""核心结论卡：把证据引擎的结果翻译成“发现什么 / 可靠吗 / 能说到什么程度 / 不能说什么 / 下一步”。

- 数字只来自引擎（证据卡、主模型、XGBoost）；这里只做取舍与措辞，文字由模板生成并走 t()。
- 聚焦模式（指定了核心变量）：只对核心变量出结论，控制变量一律“不解读”。
- 探索模式（没有核心变量）：并列呈现候选因素，并写明各系数的估计对象不同（Table 2 fallacy）。
- 措辞上限（D2）：设计 claim_cap == "exploratory" 时，“强 / 中等关联证据”不出现，改为“探索性关联（统计证据：强 / 中等）”。
- reliability.level 只取 green / yellow / red（模型级风险与关注变量证据等级中最差者），不是分数。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .data.dictionary import label
from .design import ResearchDesign
from .evidence import ASSOCIATION_ZH, SCENARIO_USE_ZH, scenario_use
from .i18n import t

LEVEL_ORDER = {"green": 0, "yellow": 1, "red": 2}
_ASSOC_LEVEL = {"strong": "green", "moderate": "yellow", "weak": "yellow", "none": "yellow", "unstable": "red"}
_ASSOC_SORT = {"strong": 0, "moderate": 1, "unstable": 2, "weak": 3, "none": 4}
# 设计层面的提示：这些的建议值得放进“下一步”
_DESIGN_ADVICE_CODES = ("DESIGN_MEDIATOR", "DESIGN_ACCOUNTING_IDENTITY", "DESIGN_DEV_STAGE", "DESIGN_NO_CONTROLS")


def _pfmt(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _worst(levels: list[str]) -> str:
    return max(levels, key=lambda lv: LEVEL_ORDER[lv]) if levels else "yellow"


@dataclass
class CoreConclusion:
    headline: str
    found: list[dict[str, Any]] = field(default_factory=list)
    reliability: dict[str, Any] = field(default_factory=dict)
    can_say: list[str] = field(default_factory=list)
    cannot_say: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    design_status: str = "preset"
    claim_cap: str = "exploratory"
    mode: str = "exploratory"
    focus: list[str] = field(default_factory=list)  # 结论所针对的变量（显示名）

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sections(self) -> list[tuple[str, list[str]]]:
        """五个问题与各自的要点（界面 / 报告共用的顺序）。"""
        found = [f["text"] for f in self.found]
        rel = [self.reliability.get("text", "")] + list(self.reliability.get("lines", []))
        return [(t("我发现了什么"), found), (t("可靠吗"), [r for r in rel if r]), (t("能说到什么程度"), self.can_say), (t("不能说什么"), self.cannot_say), (t("下一步"), self.next_steps)]

    def to_markdown(self) -> str:
        out = [f"**{self.headline}**", ""]
        for title, items in self.sections():
            if not items:
                continue
            out.append(f"**{title}**")
            out += [f"- {i}" for i in items]
            out.append("")
        return "\n".join(out).rstrip()


def _evidence_text(card: Any, cap: str) -> str:
    if cap == "exploratory" and card.association in ("strong", "moderate"):
        return t("探索性关联（统计证据：{lv}）", lv=t("强") if card.association == "strong" else t("中等"))
    return t(ASSOCIATION_ZH[card.association])


def _found_item(card: Any, cap: str, role: str) -> dict[str, Any]:
    ev = _evidence_text(card, cap)
    text = t("{v}（{d}）：β = {b:+.3f}，p {p}；{ev}", v=card.label, d=card.direction or "·", b=card.beta, p=_pfmt(card.p), ev=ev)
    if card.headline:
        text += t("（{h}）", h=card.headline)
    return {"variable": card.variable, "label": card.label, "direction": card.direction, "beta": card.beta, "p": card.p, "association": card.association, "evidence": ev, "headline": card.headline, "role": role, "text": text}


def build_conclusion(
    design: ResearchDesign,
    cards: list[Any],
    *,
    name_map: Optional[dict[str, str]] = None,
    main: Any = None,
    model_level: str = "green",
    xgb: Any = None,
    design_warnings: Optional[list[Any]] = None,
) -> CoreConclusion:
    """生成核心结论卡。name_map：设计里的变量名 → 证据卡里的列名（滞后后缀）；缺省按同名。"""
    cap, focused = design.claim_cap, bool(design.core)
    y = label(design.outcome) if design.outcome else ""
    by_var = {c.variable: c for c in cards}
    nm = name_map or {}
    if focused:
        focus_cards = [by_var[nm.get(v, v)] for v in design.core if nm.get(v, v) in by_var]
    else:
        focus_cards = sorted(cards, key=lambda c: _ASSOC_SORT.get(c.association, 9))
    role = "core" if focused else "candidate"
    strong_mod = [c for c in focus_cards if c.association in ("strong", "moderate")]
    unstable = [c for c in focus_cards if c.association == "unstable"]
    shown = strong_mod + unstable + ([c for c in focus_cards if c.association not in ("strong", "moderate", "unstable")] if focused else [])
    found = [_found_item(c, cap, role) for c in shown]
    rest = [] if focused else [c for c in focus_cards if c not in shown]
    if rest:
        found.append({"variable": "", "label": "", "role": "rest", "text": t("其余 {n} 个候选因素没有可靠的关联证据：{names}", n=len(rest), names="、".join(c.label for c in rest))})
    focus_labels = [c.label for c in focus_cards] if focused else [c.label for c in strong_mod]
    names_txt = "、".join(c.label for c in strong_mod)

    # ---- 一句话
    if not cards:
        headline = t("还没有证据卡：先运行分析与稳健性检查。")
    elif focused:
        if strong_mod:
            headline = t("核心变量 {names}：在这套设计下观察到与{y}的{cap}。", names=names_txt, y=y, cap=t("探索性关联") if cap == "exploratory" else t("条件关联"))
        else:
            headline = t("核心变量 {names}：在这套设计下没有可靠的关联证据。", names="、".join(c.label for c in focus_cards))
    else:
        if strong_mod:
            headline_key = "在预设设计下，{k} 个候选因素中有 {m} 个与{y}显示出探索性关联：{names}。" if design.status == "preset" else "在待确认设计下，{k} 个候选因素中有 {m} 个与{y}显示出探索性关联：{names}。"
            headline = t(headline_key, k=len(cards), m=len(strong_mod), y=y, names="、".join(f"{c.label}（{c.direction}）" for c in strong_mod))
        else:
            headline = t("在预设设计下，没有候选因素与{y}达到可报告的关联证据要求。" if design.status == "preset" else "在待确认设计下，没有候选因素与{y}达到可报告的关联证据要求。", y=y)
    if unstable:
        headline += t("{names} 的方向在不同设定下不稳定。", names="、".join(c.label for c in unstable))

    # ---- 可靠吗
    model_text = {"green": t("模型级：未发现影响整个模型的问题"), "yellow": t("模型级：可解释，但有重要限制（见诊断）"), "red": t("模型级：存在影响整个模型的问题，结论不应发布")}[model_level]
    rel_cards = focus_cards if focused else [c for c in focus_cards if c.association in ("strong", "moderate", "unstable")]
    rel_levels = [model_level] + [_ASSOC_LEVEL[c.association] for c in rel_cards]
    rel_lines = [t("{v}：{ev}", v=c.label, ev=_evidence_text(c, cap)) + (t("（{h}）", h=c.headline) if c.headline else "") for c in rel_cards]
    reliability = {"level": _worst(rel_levels), "model_level": model_level, "text": model_text, "lines": rel_lines}

    # ---- 能说到什么程度
    can: list[str] = []
    if strong_mod:
        if cap == "exploratory":
            ctrl = t("并列的 {n} 个候选因素", n=len(cards)) if not focused else t("已选控制变量")
            key = "在这套预设设计下（控制{ctrl}与实体、时间效应），观察到 {names} 与{y}的探索性条件关联。" if design.status == "preset" else "在这套待确认设计下（控制{ctrl}与实体、时间效应），观察到 {names} 与{y}的探索性条件关联。"
            can.append(t(key, ctrl=ctrl, names=names_txt, y=y))
        else:
            ctrl = "、".join(label(c) for c in design.controls) if design.controls else t("（未设控制变量）")
            can.append(t("在控制 {ctrl}、实体长期差异与各期共同冲击后，{names} 与{y}存在条件关联。", ctrl=ctrl, names=names_txt, y=y))
    elif cards:
        can.append(t("目前没有可以报告的关联；能说的只有“在这套设计下没有发现可靠关联”。"))
    r2 = None if main is None else main.fit_metrics.get("r2_within_twoway")
    if r2 is not None:
        can.append(t("模型解释力：双向去均值 within R² = {r2:.3f}（关联的统计显著不等于解释了多少变化）。", r2=float(r2)))
    cv = None if xgb is None else xgb.fit_metrics.get("cv_r2")
    if cv is not None:
        can.append(t("预测价值（与关联强弱是两个问题，不互相验证）：这些变量的样本外 R² = {cv:.3f}。", cv=float(cv)))
    if focus_cards:
        uses = [f"{c.label}：{t(SCENARIO_USE_ZH[scenario_use(c)['level']])}" for c in focus_cards[:4]]
        can.append(t("情景推演的可用程度：{items}。", items="；".join(uses)))

    # ---- 不能说什么
    who = "、".join(focus_labels) or t("这些变量")
    cannot = [
        t("不能说 {who} 导致、促进或拖累了{y}：因果未识别（反向因果、遗漏变量、测量误差都可能存在）。", who=who, y=y),
        t("不能用于政策决策（决策状态：不可用于决策）。"),
    ]
    if unstable:
        cannot.append(t("{names} 的方向在不同设定下不稳定，不应形成方向性结论。", names="、".join(c.label for c in unstable)))
    if design.status == "preset":
        cannot.append(t("该设计是系统预设、未经研究问题论证：变量选择、滞后与控制集合都可能改变结论。"))
    elif design.status == "proposed":
        cannot.append(t("该设计是未经研究者确认的草案：变量选择、滞后与控制集合都可能改变结论。"))
    elif design.status == "needs_review":
        cannot.append(t("数据结构或字段画像已变化，原确认设计需要重新核对；当前结论仅供探索。"))
    if not focused:
        cannot.append(t("各变量的系数都是“控制其余变量之后”的偏关联，估计对象各不相同，不能当作同一个效应来比较大小。"))
    else:
        controls_txt = "、".join(label(c) for c in design.controls)
        cannot.append(t("控制变量（{names}）的系数不解读：它们只用来减少共同因素的干扰。", names=controls_txt) if controls_txt else t("没有设置控制变量：遗漏变量的风险较大。"))

    # ---- 下一步
    nxt: list[str] = []
    if design.status == "needs_review":
        nxt.append(t("请在“研究设计”里核对原有设定并重新确认。"))
    elif design.status != "confirmed" or not focused:
        nxt.append(t("在“研究设计”里指定核心变量与控制变量并确认，让结论不再是探索性的。"))
    nxt += [t("检查 {v}：{h}", v=c.label, h=c.headline or t("方向不稳定")) for c in unstable]
    for w in (design_warnings or []):
        if w.code in _DESIGN_ADVICE_CODES and w.suggestion and w.suggestion not in nxt:
            nxt.append(w.suggestion)
    if model_level != "green":
        nxt.append(t("先看模型诊断（影响整个模型的问题会限制所有结论）。"))
    nxt.append(t("若要回答因果问题，需要明确处理变量与识别策略（因果分析路线）。"))

    return CoreConclusion(headline=headline, found=found, reliability=reliability, can_say=can, cannot_say=cannot, next_steps=nxt,
                          design_status=design.status, claim_cap=cap, mode=design.mode, focus=focus_labels)


__all__ = ["CoreConclusion", "build_conclusion"]
