from fastapi import FastAPI
from .engine import compare_backtests, run_backtest
from .schemas import BacktestComparisonRequest, BacktestRequest

app = FastAPI(title="Backtest Engine", version="1.0.0")
results: dict[str, dict[str, object]] = {}


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "executionModel": "realistic-execution-v1",
        "causalNextBarFills": True,
        "profitabilityGuaranteed": False,
    }


@app.post("/backtest/run")
def run(request: BacktestRequest) -> dict[str, object]:
    result = run_backtest(request)
    results[request.backtest_id] = result
    return result


@app.post("/backtest/compare")
def compare(request: BacktestComparisonRequest) -> dict[str, object]:
    result = compare_backtests(request)
    results[request.comparison_id] = result
    return result


@app.get("/backtest/{backtest_id}")
def get(backtest_id: str) -> dict[str, object]:
    return results.get(
        backtest_id,
        {"backtest_id": backtest_id, "status": "not_found"},
    )
