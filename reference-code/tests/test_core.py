"""U-C1 / U-C2：ModelResult 序列化、Warning 等级、run_model 未注册模型。"""
import json

import numpy as np
import pandas as pd
import pytest

from qip.core import ConfigError, ModelConfig, ModelError, ModelResult, Warning, run_model, worst_level


def make_result() -> ModelResult:
    r = ModelResult(
        model="demo",
        coefficients={"const": 1.0, "x": 2.5},
        standard_errors={"const": 0.1, "x": 0.5},
        confidence_intervals={"const": (0.8, 1.2), "x": (1.5, 3.5)},
        pvalues={"const": 0.0, "x": 0.01},
        fit_metrics={"r2": 0.5, "n_obs": 100},
        diagnostics={"vif": {"level": "green", "table": pd.DataFrame({"v": ["x"], "vif": [1.2]})}},
        predictions=pd.Series([1.0, 2.0, np.nan], index=[0, 1, 2]),
        attribution={"kind": "regression"},
        causal_effect={},
        metadata={"n_obs": 100, "arr": np.array([1, 2, 3])},
    )
    r.add_warning("yellow", "TEST", "message", "suggestion", value=np.float64(1.5))
    r.artifacts["unserializable"] = object()
    return r


def test_result_roundtrip():
    r = make_result()
    s = r.to_json()
    json.loads(s)  # 合法 JSON
    back = ModelResult.from_json(s)
    assert back.model == "demo"
    assert back.coefficients == r.coefficients
    assert back.confidence_intervals["x"] == (1.5, 3.5)
    assert back.warnings[0].level == "yellow" and back.warnings[0].value == 1.5
    assert isinstance(back.diagnostics["vif"]["table"], pd.DataFrame)
    assert back.predictions is not None and len(back.predictions) == 3
    assert back.metadata["arr"] == [1, 2, 3]
    assert "unserializable" not in back.artifacts


def test_warning_level_validation():
    with pytest.raises(ValueError):
        Warning(level="orange", code="X", message="m")  # type: ignore[arg-type]
    assert worst_level([Warning("green", "a", "m"), Warning("red", "b", "m"), Warning("yellow", "c", "m")]) == "red"
    assert worst_level([]) == "green"


def test_coef_table_and_significance():
    r = make_result()
    t = r.coef_table()
    assert list(t.index) == ["const", "x"]
    assert t.loc["x", "stars"] == "**"
    assert r.significant() == ["x"]
    assert r.risk_level == "yellow"


def test_config_validation():
    with pytest.raises(ConfigError):
        ModelConfig(model="ols", y="y", x=["y", "x"])
    with pytest.raises(ConfigError):
        ModelConfig(model="ols", y="y", x=["x", "x"])
    c = ModelConfig(model="ols", y="y", x="x", options={"cov": "HC1"})
    assert c.x == ["x"] and c.opt("cov") == "HC1" and c.opt("missing", 3) == 3
    assert ModelConfig.from_dict(c.to_dict()) == c
    assert c.with_options(cov="HC3").opt("cov") == "HC3" and c.opt("cov") == "HC1"


def test_run_model_unregistered():
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 4.0]})
    with pytest.raises(ModelError):
        run_model(ModelConfig(model="no_such_model", y="y", x=["x"]), df)
