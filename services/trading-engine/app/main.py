from datetime import date, datetime
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Query

from .config import settings
from .mt5_client import Mt5Client
from .schemas import (
    DemoSmokeTestRequest,
    DemoSmokeTestResponse,
    DemoSessionResetRequest,
    OrderPlanRequest,
    OrderPlanResponse,
    OrderRequest,
    OrderResponse,
    PositionProtectionRequest,
    ReconcileExecutionRequest,
    RuntimeSettingsRequest,
    Strategy,
)
from .runtime_settings import apply_runtime_settings, runtime_settings_status

app = FastAPI(
    title="Forex AI Trading Engine",
    version="0.3.0",
    description="Risk-gated MT5 execution. Not financial advice.",
)
client = Mt5Client(settings)


def assert_execution_secret(
    value: Annotated[str | None, Header(alias="x-execution-secret")] = None,
) -> None:
    if value != settings.api_internal_secret:
        raise HTTPException(status_code=403, detail="EXECUTION_SECRET_REQUIRED")


@app.get("/health")
async def health() -> dict[str, object]:
    # Keep this probe independent of the synchronous MT5 IPC calls.  A
    # disconnected/half-updated terminal must be reported as degraded telemetry
    # without starving the watchdog or dashboard health checks.
    return {
        "status": "ok",
        "mt5Configured": settings.mt5_enabled,
        "tradingMode": settings.trading_mode,
        "autoTradeEnabled": settings.auto_trade_enabled,
        "liveTradingEnabled": settings.live_trading_enabled,
        "mt5Connection": client.connection_status(),
        "runtimeSettings": runtime_settings_status(),
    }


@app.post("/runtime-settings")
def update_runtime_settings(
    request: RuntimeSettingsRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> dict[str, object]:
    assert_execution_secret(x_execution_secret)
    try:
        return apply_runtime_settings(settings, client, request)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/account")
def account() -> dict[str, object]:
    return client.account()


@app.get("/account/daily-pnl")
def account_daily_pnl(
    account_day: date | None = Query(default=None),
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> dict[str, object]:
    assert_execution_secret(x_execution_secret)
    return client.daily_account_pnl(account_day)


@app.get("/symbols")
def symbols() -> list[dict[str, object]]:
    return client.symbols()


@app.get("/candles")
def candles(
    symbol: str,
    timeframe: str = "M15",
    limit: int = Query(default=500, ge=10, le=5000),
    include_current: bool = Query(default=False),
    start_pos: int = Query(default=0, ge=0, le=2_000_000),
) -> list[dict[str, object]]:
    try:
        return client.candles(
            symbol,
            timeframe,
            limit,
            include_current=include_current,
            start_pos=start_pos,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/tick")
def tick(symbol: str) -> dict[str, object]:
    return client.tick(symbol)


@app.get("/ticks/history")
def ticks_history(
    symbol: str,
    from_timestamp: datetime,
    limit: int = Query(default=10_000, ge=1, le=50_000),
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> list[dict[str, object]]:
    assert_execution_secret(x_execution_secret)
    try:
        return client.ticks_from(symbol, from_timestamp, limit)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/spread")
def spread(symbol: str) -> dict[str, object]:
    result = client.tick(symbol)
    points = result.get("spreadPoints")
    return {
        **result,
        "maxAllowedSpreadPoints": settings.max_spread_for(symbol),
        "isSpreadAllowed": (
            isinstance(points, float)
            and points <= settings.max_spread_for(symbol)
        ),
    }


@app.get("/fast-scalp/data")
def fast_scalp_data(
    symbol: str,
    limit: int = Query(default=200, ge=70, le=20000),
    opening_seconds: int = Query(default=5, ge=1, le=20),
    include_current: bool = Query(default=True),
    include_history_opening: bool = Query(default=True),
) -> list[dict[str, object]]:
    """Return M1 bars plus the observable opening microstructure.

    The current bar is included only when requested.  Opening statistics are
    made from MT5 ticks observed during the first ``opening_seconds`` of each
    minute; no future part of the target candle is used as a feature.
    """
    try:
        return client.fast_scalp_data(
            symbol,
            limit,
            opening_seconds,
            include_current=include_current,
            include_history_opening=include_history_opening,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/positions")
def positions() -> list[dict[str, object]]:
    return client.positions()


@app.get("/position/outcome")
def position_outcome(
    position_ticket: int = Query(ge=1),
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> dict[str, object]:
    assert_execution_secret(x_execution_secret)
    return client.position_outcome(position_ticket)


@app.get("/risk-snapshot")
def risk_snapshot(
    strategy: Strategy = Query(default="standard"),
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> dict[str, object]:
    assert_execution_secret(x_execution_secret)
    return client.risk_snapshot(strategy)


@app.post("/research/demo-session/reset")
def reset_demo_research_session(
    request: DemoSessionResetRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> dict[str, object]:
    """Start an audited Unified-candidate Demo soft-counter epoch."""
    assert_execution_secret(x_execution_secret)
    try:
        return client.reset_demo_research_session(request.action)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/order/plan", response_model=OrderPlanResponse)
def plan_order(
    order: OrderPlanRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> OrderPlanResponse:
    assert_execution_secret(x_execution_secret)
    return client.plan_order(order)


@app.post("/order/check", response_model=OrderResponse)
def check_order(
    order: OrderRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> OrderResponse:
    assert_execution_secret(x_execution_secret)
    return client.check_order(order)


@app.post("/order/send", response_model=OrderResponse)
def send_order(
    order: OrderRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> OrderResponse:
    assert_execution_secret(x_execution_secret)
    return client.send_order(order)


@app.post("/execution/reconcile", response_model=OrderResponse)
def reconcile_execution(
    request: ReconcileExecutionRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> OrderResponse:
    assert_execution_secret(x_execution_secret)
    return client.reconcile_execution(request.execution_id)


@app.post("/order/demo-smoke-test", response_model=DemoSmokeTestResponse)
def demo_smoke_test(
    request: DemoSmokeTestRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> DemoSmokeTestResponse:
    """Open, verify and promptly close tiny diagnostic deals on MT5 demo.

    This deliberately bypasses model approval because it is an execution-path
    diagnostic, not a trading signal.  Its independent magic/comment keep it
    out of model feedback and strategy risk/performance accounting.
    """
    assert_execution_secret(x_execution_secret)
    return client.demo_smoke_test(request)


@app.post("/order/close", response_model=OrderResponse)
def close_order(
    position_ticket: int,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> OrderResponse:
    assert_execution_secret(x_execution_secret)
    return client.close(position_ticket)


@app.post("/position/protect", response_model=OrderResponse)
def protect_position(
    request: PositionProtectionRequest,
    x_execution_secret: Annotated[
        str | None,
        Header(alias="x-execution-secret"),
    ] = None,
) -> OrderResponse:
    """Tighten, never widen, a managed MT5 Demo position's server-side SL."""
    assert_execution_secret(x_execution_secret)
    return client.protect_position(request)
