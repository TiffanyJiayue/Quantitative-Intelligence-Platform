"""核心结论卡：聚焦 / 探索两种模式、措辞上限、可靠性等级、能说 / 不能说 / 下一步。"""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from qip.conclusion import build_conclusion
from qip.design import ResearchDesign
from qip.core.result import Warning
from qip.evidence import EvidenceCard


def card(var, assoc, beta=-0.04, p=0.001, headline="", direction="−"):
    return EvidenceCard(variable=var, label=var.upper(), direction=direction, beta=beta, se=0.01, p=p, association=assoc, headline=headline)


@pytest.fixture()
def cards():
    return [card("a_l1", "strong", p=1e-6), card("b_l1", "moderate", beta=0.1, p=0.02, headline="系数随时期变化", direction="+"),
            card("c_l1", "unstable", headline="一阶差分显著反向"), card("d_l1", "weak", p=0.2), card("e_l1", "none", p=0.7)]


@pytest.fixture()
def preset():
    return ResearchDesign(outcome="gdp_growth_pct", candidates=["a", "b", "c", "d", "e"], entity="e", time="t", status="preset")


MAIN = SimpleNamespace(fit_metrics={"r2_within_twoway": 0.0371})
XGB = SimpleNamespace(fit_metrics={"cv_r2": -0.011})
NAMES = {k: f"{k}_l1" for k in "abcde"}


def test_preset_design_caps_the_wording_at_exploratory(preset, cards):
    c = build_conclusion(preset, cards, name_map=NAMES, main=MAIN, model_level="yellow", xgb=XGB)
    md = c.to_markdown()
    assert c.claim_cap == "exploratory" and c.mode == "exploratory" and c.design_status == "preset"
    assert "强关联证据" not in md and "中等关联证据" not in md and "稳健关联" not in md
    assert "探索性关联（统计证据：强）" in md and "探索性关联（统计证据：中等）" in md
    assert [f["label"] for f in c.found if f["role"] == "candidate"] == ["A_L1", "B_L1", "C_L1"]
    assert c.found[-1]["role"] == "rest" and "D_L1" in c.found[-1]["text"] and "E_L1" in c.found[-1]["text"]
    assert c.headline.startswith("在预设设计下") and "C_L1 的方向在不同设定下不稳定" in c.headline


def test_reliability_is_only_a_traffic_light(preset, cards):
    c = build_conclusion(preset, cards, main=MAIN, model_level="yellow")
    assert c.reliability["level"] == "red" and c.reliability["model_level"] == "yellow"
    calm = [x for x in cards if x.association != "unstable"]
    assert build_conclusion(preset, calm, model_level="yellow").reliability["level"] == "yellow"
    assert build_conclusion(preset, calm, model_level="green").reliability["level"] == "yellow"  # 中等证据 → 黄
    only_strong = [card("a_l1", "strong")]
    assert build_conclusion(preset, only_strong, model_level="green").reliability["level"] == "green"
    assert build_conclusion(preset, only_strong, model_level="red").reliability["level"] == "red"
    assert all(isinstance(v, str) for v in (c.reliability["level"], c.reliability["text"]))


def test_cannot_say_always_has_causal_and_decision_and_preset_notes(preset, cards):
    c = build_conclusion(preset, cards, model_level="green")
    joined = "\n".join(c.cannot_say)
    assert "不能说" in joined and "因果未识别" in joined and "不能用于政策决策" in joined
    assert "未经研究问题论证" in joined and "偏关联" in joined and "C_L1" in joined
    assert "研究设计" in "\n".join(c.next_steps) and "因果" in c.next_steps[-1]
    assert any("检查 C_L1" in s for s in c.next_steps)


def test_numbers_come_from_the_engine_objects(preset, cards):
    c = build_conclusion(preset, cards, name_map=NAMES, main=MAIN, xgb=XGB, model_level="green")
    txt = "\n".join(c.can_say)
    assert "0.037" in txt and "-0.011" in txt and "情景推演的可用程度" in txt
    a = next(f for f in c.found if f["variable"] == "a_l1")
    assert a["beta"] == -0.04 and "p < 0.001" in a["text"]
    b = next(f for f in c.found if f["variable"] == "b_l1")
    assert "+0.100" in b["text"] and "p = 0.020" in b["text"] and "（系数随时期变化）" in b["text"]


def test_focused_confirmed_design_speaks_only_about_core(preset, cards):
    d = replace(preset, core=["a"], controls=["b", "e"], status="confirmed")
    c = build_conclusion(d, cards, name_map=NAMES, main=MAIN, model_level="green")
    md = c.to_markdown()
    assert c.claim_cap == "association" and c.mode == "focused" and c.focus == ["A_L1"]
    assert [f["label"] for f in c.found] == ["A_L1"] and "强关联证据" in c.found[0]["text"]  # 确认后可以用证据等级措辞
    assert c.headline.startswith("核心变量 A_L1") and "条件关联" in c.headline
    joined = "\n".join(c.cannot_say)
    assert "控制变量（" in joined and "不解读" in joined and "未经研究问题论证" not in joined and "偏关联" not in joined
    assert "B_L1" not in c.headline and "探索性" not in md


def test_focused_but_unconfirmed_is_still_exploratory(preset, cards):
    d = replace(preset, core=["b"], controls=["a"], status="preset")
    c = build_conclusion(d, cards, name_map=NAMES, model_level="green")
    assert c.claim_cap == "exploratory" and "探索性关联（统计证据：中等）" in c.found[0]["text"] and "中等关联证据" not in c.to_markdown()


def test_no_cards_and_design_advice_and_serialisation(preset):
    empty = build_conclusion(preset, [], model_level="green")
    assert empty.headline.startswith("还没有证据卡") and empty.found == []
    w = [Warning("yellow", "DESIGN_DEV_STAGE", "m", "考虑把人均 GDP 加入控制"), Warning("yellow", "DESIGN_NO_LAG", "m2", "不应出现"), Warning("yellow", "DESIGN_DEV_STAGE", "m3", "考虑把人均 GDP 加入控制")]
    c = build_conclusion(preset, [card("a_l1", "strong")], name_map=NAMES, model_level="green", design_warnings=w)
    assert c.next_steps.count("考虑把人均 GDP 加入控制") == 1 and "不应出现" not in c.next_steps
    d = json.loads(json.dumps(c.to_dict(), ensure_ascii=False))
    assert set(d) >= {"headline", "found", "reliability", "can_say", "cannot_say", "next_steps", "claim_cap", "design_status"}
    assert [s for s, _ in c.sections()] == ["我发现了什么", "可靠吗", "能说到什么程度", "不能说什么", "下一步"]
