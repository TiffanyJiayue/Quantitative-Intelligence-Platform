"""路线注册表：每一格都有明确状态；不支持的给替代；说明文字三语齐全；面向服务层 / 设计页的一致性。"""
import pytest

from qip import service
from qip.design import FLOW_QUESTIONS
from qip.i18n import TRANSLATIONS
from qip.routes import OUTCOME_NOTE, QUESTION_ORDER, ROUTES, STATUS_ZH, STRUCTURE_ZH, STRUCTURES, route_for, support_matrix


def test_every_question_structure_cell_has_a_route():
    assert set(QUESTION_ORDER) == set(FLOW_QUESTIONS)
    for q in QUESTION_ORDER:
        for s in STRUCTURES:
            r = route_for(s, q)
            assert r.status in STATUS_ZH and r.note and r.question_type == q
            assert r.structure in (s, "any")
            if r.status == "unsupported":
                assert r.alternative and not r.runnable and r.page == ""  # 不支持的要给最接近的替代，且没有页面
            else:
                assert r.page and r.runnable
    assert len({(r.question_type, r.structure) for r in ROUTES}) == len(ROUTES)  # 没有重复


def test_current_capability_is_stated_honestly():
    assert route_for("panel", "association").status == "supported" and route_for("panel", "association").page == "econ"
    assert route_for("cross_section", "association").status == "partial"
    assert route_for("time_series", "association").status == "partial" and route_for("time_series", "predict").status == "partial"
    assert route_for("time_series", "predict").page == "ml" and "rolling_validation" in route_for("time_series", "predict").methods
    assert route_for("time_series", "causal").status == "unsupported" and route_for("time_series", "scenario").status == "unsupported"
    assert route_for("panel", "causal").needs and "处理变量与处理时点" in route_for("panel", "causal").needs
    assert route_for("anything", "describe").structure == "any" and route_for("nonsense", "association").structure == "cross_section"
    assert route_for("panel", "predict").page == "ml" and route_for("cross_section", "causal").methods[0] == "regression_adjustment"


def test_support_matrix_shape():
    m = support_matrix()
    assert list(m.columns) == ["问题", "面板", "横截面", "时间序列"] and len(m) == 5
    assert all(("🟢" in v or "🟡" in v or "🔴" in v) for v in m["面板"])
    assert m.loc[m["问题"] == FLOW_QUESTIONS["association"], "时间序列"].iloc[0].startswith("🟡")


def test_all_route_texts_are_translated():
    keys = [OUTCOME_NOTE, *STATUS_ZH.values(), *STRUCTURE_ZH.values(), "问题"]
    for r in ROUTES:
        keys += [r.note, *r.needs] + ([r.alternative] if r.alternative else [])
    missing = [k for k in keys if k not in TRANSLATIONS]
    assert not missing, missing


def test_service_uses_the_route_registry():
    d = service.propose_design("wdi", question_type="association")
    assert d["route"]["status"] == "supported" and d["route"]["page"] == "econ" and d["method"]["route"]["key"] == "association:panel" and d["outcome_note"]
    pr = service.propose_design("wdi", question_type="predict")
    assert pr["route"]["key"] == "predict:panel" and pr["route"]["status_zh"] == "支持"
    err = service.run_analysis("local:lalonde.csv")  # 横截面：不能一键，错误里带路线说明与替代
    assert "error" in err and "OLS" in err["error"] + err["hint"] and err["available"]["route"]["status"] == "partial"
