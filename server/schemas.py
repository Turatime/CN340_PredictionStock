from typing import Any, Literal

from pydantic import BaseModel, Field

Ticker = Literal['ADVANC', 'KBANK']


class PageBase(BaseModel):
    source: Literal['pending'] = 'pending'
    ticker: Ticker


class OverviewPage(PageBase):
    latest_price: dict[str, Any] | None = None
    previous_close: float | None = None
    predictions: dict[str, dict[str, Any] | None] = Field(default_factory=dict)
    task4_position: float | None = None
    latest_job: dict[str, Any] | None = None


class PredictionsPage(PageBase):
    rows: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, float | None] = Field(default_factory=dict)


class TradingPage(PageBase):
    decisions: list[dict[str, Any]] = Field(default_factory=list)
    prices_daily: list[dict[str, Any]] = Field(default_factory=list)
    note: str = 'ยังไม่มีข้อมูลพอร์ต รอการเชื่อมแหล่งข้อมูล'


class SystemPage(PageBase):
    job_runs: list[dict[str, Any]] = Field(default_factory=list)
    model_runs: list[dict[str, Any]] = Field(default_factory=list)
