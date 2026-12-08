"""ModelConfig：run_model 的统一配置。"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from .errors import ConfigError


@dataclass
class ModelConfig:
    """模型配置。

    model:   注册表中的模型名，如 "ols" / "panel_fe" / "xgboost" / "did"。
    y:       因变量。
    x:       解释变量列表。
    entity:  面板实体列（国家）。
    time:    面板时间列（年份）。
    options: 模型特定参数，如 {"cov": "clustered", "time_effects": True}。
    random_state: 随机种子，写入 metadata 保证可复现。
    """

    model: str
    y: str
    x: list[str] = field(default_factory=list)
    entity: Optional[str] = None
    time: Optional[str] = None
    options: dict[str, Any] = field(default_factory=dict)
    random_state: int = 42

    def __post_init__(self) -> None:
        if not self.model:
            raise ConfigError("model 不能为空")
        if not self.y:
            raise ConfigError("y 不能为空")
        if isinstance(self.x, str):
            self.x = [self.x]
        self.x = list(self.x)
        if self.y in self.x:
            raise ConfigError(f"因变量 {self.y} 不能同时出现在解释变量中")
        if len(set(self.x)) != len(self.x):
            raise ConfigError("解释变量重复")

    def opt(self, key: str, default: Any = None) -> Any:
        return self.options.get(key, default)

    def with_options(self, **kw: Any) -> "ModelConfig":
        new = dict(self.options)
        new.update(kw)
        return ModelConfig(model=self.model, y=self.y, x=list(self.x), entity=self.entity, time=self.time, options=new, random_state=self.random_state)

    def replace(self, **kw: Any) -> "ModelConfig":
        d = self.to_dict()
        d.update(kw)
        return ModelConfig.from_dict(d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        return cls(
            model=d["model"],
            y=d["y"],
            x=list(d.get("x", [])),
            entity=d.get("entity"),
            time=d.get("time"),
            options=dict(d.get("options", {})),
            random_state=int(d.get("random_state", 42)),
        )

    def is_panel(self) -> bool:
        return bool(self.entity and self.time)
