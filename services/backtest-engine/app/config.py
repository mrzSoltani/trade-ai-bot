from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / '.env', extra="ignore")
    backtest_initial_balance: float = 10_000
    backtest_commission_per_lot: float = 0
    backtest_use_spread: bool = True
    backtest_use_slippage: bool = True
    backtest_slippage_points: float = 5
settings = Settings()
