"""所有实验参数集中定义，未知参数直接报错，避免拼写错误被忽略。"""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import yaml


@dataclass(frozen=True)
class Config:
    start: str = "2016-01-01"
    end: str = "2025-12-31"
    warmup_start: str = "2014-10-01"
    research_end: str = "2023-12-31"
    validation_end: str = "2024-12-31"
    neutralization: str = "industry_l1"
    min_group_size: int = 5
    normalization: str = "none"
    winsor_method: str = "none"
    winsor_k: float = 3.0
    winsor_quantile: float = .05
    decay: int = 0
    delay: int = 1
    gross_exposure: float = 1.0
    initial_cash: float = 1_000_000
    max_stale_days: int = 20
    stale_price_policy: str = "error"  # settle_last: 研究用末次可用估值假设现金结算
    annualization: int = 252
    horizons: list[int] = field(default_factory=lambda: [1, 5, 20])
    quantiles: int = 5
    strict_pit: bool = True

    exclude_st: bool = True
    min_listing_years: int = 1

    def __post_init__(self):
        if type(self.exclude_st) is not bool or type(self.min_listing_years) is not int or self.min_listing_years < 0:
            raise ValueError("exclude_st 需要布尔值，min_listing_years 需要非负整数")
        # 两个截止日相同表示验证期为空，研究期结束后直接进入测试期。
        if not self.warmup_start < self.start <= self.research_end <= self.validation_end < self.end:
            raise ValueError("需要 warmup < start <= research_end <= validation_end < end")
        # 当前输入契约是收盘后可用的日线信号，不允许同日开盘成交。
        if self.delay < 1 or self.decay < 0:
            raise ValueError("收盘信号要求 delay>=1, decay>=0")
        if not 0 < self.gross_exposure <= 1:
            raise ValueError("总敞口必须在 (0,1]；本版不支持杠杆")
        if self.normalization not in {"none", "rank", "zscore", "median"}:
            raise ValueError("normalization 参数无效")
        if self.winsor_method not in {"none", "mad", "std", "quantile"} or self.winsor_k <= 0 or not 0 < self.winsor_quantile < .5:
            raise ValueError("去极值参数无效")
        if self.initial_cash <= 0 or self.min_group_size < 2 or self.quantiles < 2:
            raise ValueError("现金、组大小、分层数无效")
        if type(self.max_stale_days) is not int or self.max_stale_days < 1:
            raise ValueError("max_stale_days 必须为正整数")
        if self.stale_price_policy not in {"error", "settle_last"}:
            raise ValueError("stale_price_policy 必须为 error 或 settle_last")
        if not self.horizons or any(not isinstance(h, int) or h < 1 for h in self.horizons):
            raise ValueError("horizons 必须为正整数列表")

    @classmethod
    def load(cls, path):
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return asdict(self)
