from fastapi import FastAPI, HTTPException

from .features import (
    FEATURE_SET_VERSION,
    REGIME_MODEL_VERSION,
    calculate,
)
from .schemas import FeatureRequest

app = FastAPI(title="Feature Engine", version="0.2.0")


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "featureSetVersion": FEATURE_SET_VERSION,
        "regimeModelVersion": REGIME_MODEL_VERSION,
        "pointInTime": True,
    }


@app.post("/features/calculate")
def feature_calculation(payload: FeatureRequest) -> dict[str, object]:
    try:
        result = calculate(
            [
                item.model_dump(by_alias=False)
                for item in payload.candles
            ],
            as_of=payload.as_of,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "symbol": payload.symbol,
        "timeframe": payload.timeframe,
        **result,
    }
