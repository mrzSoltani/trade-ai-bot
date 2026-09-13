from __future__ import annotations

import math
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Candle(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        allow_inf_nan=False,
    )

    timestamp: datetime
    available_time: datetime | None = Field(
        default=None,
        alias="availableTime",
    )
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    tick_volume: float | None = Field(
        alias="tickVolume",
        default=None,
        ge=0,
    )
    real_volume: float | None = Field(
        alias="realVolume",
        default=None,
        ge=0,
    )
    spread: float | None = Field(default=None, ge=0)
    event_intensity: float = Field(
        alias="eventIntensity",
        default=0,
        ge=0,
        le=1,
    )

    @model_validator(mode="after")
    def validate_candle(self) -> "Candle":
        if self.timestamp.tzinfo is None:
            raise ValueError("TIMESTAMP_TIMEZONE_REQUIRED")
        if (
            self.available_time is not None
            and self.available_time.tzinfo is None
        ):
            raise ValueError("AVAILABLE_TIME_TIMEZONE_REQUIRED")
        if (
            self.available_time is not None
            and self.available_time < self.timestamp
        ):
            raise ValueError("AVAILABLE_TIME_PRECEDES_EVENT_TIME")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("CANDLE_HIGH_INVALID")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("CANDLE_LOW_INVALID")
        for value in (
            self.open,
            self.high,
            self.low,
            self.close,
            self.tick_volume,
            self.real_volume,
            self.spread,
            self.event_intensity,
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError("CANDLE_VALUE_MUST_BE_FINITE")
        return self


class FeatureRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    symbol: str = Field(min_length=1, max_length=30)
    timeframe: str = Field(min_length=1, max_length=10)
    as_of: datetime | None = Field(default=None, alias="asOf")
    candles: list[Candle] = Field(min_length=50, max_length=10_000)

    @model_validator(mode="after")
    def validate_point_in_time_contract(self) -> "FeatureRequest":
        if self.as_of is not None and self.as_of.tzinfo is None:
            raise ValueError("AS_OF_TIMEZONE_REQUIRED")
        timeframe_minutes = {
            "M1": 1,
            "M5": 5,
            "M15": 15,
            "H1": 60,
            "H4": 240,
            "D1": 1_440,
        }.get(self.timeframe.upper())
        if timeframe_minutes is None:
            raise ValueError("UNSUPPORTED_POINT_IN_TIME_TIMEFRAME")
        candle_duration = timedelta(minutes=timeframe_minutes)
        for candle in self.candles:
            earliest_availability = candle.timestamp + candle_duration
            if (
                candle.available_time is None
                or candle.available_time < earliest_availability
            ):
                candle.available_time = earliest_availability
        timestamps = [item.timestamp for item in self.candles]
        if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
            raise ValueError("CANDLES_MUST_BE_STRICTLY_CHRONOLOGICAL")
        return self
