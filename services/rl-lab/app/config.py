from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )
    scientific_cpu_threads: int = Field(default=2, ge=1, le=64)
    torch_num_interop_threads: int = Field(default=1, ge=1, le=64)
    rl_enabled: bool = True
    rl_trade_real_or_demo: bool = False
    rl_initial_balance: float = 10_000
    rl_max_episode_steps: int = 5000
    rl_policy_auto_deploy: bool = False
    rl_demo_allow_rejected_exploration: bool = False
    # Rejected policies may still emit a research-only Shadow opinion.  This
    # is deliberately separate from the broker-demo execution switch: the RL
    # service has no execution endpoint and Unified keeps their weight at 0.
    rl_shadow_allow_rejected_inference: bool = True
    rl_drawdown_limit: float = 0.20
    rl_walk_forward_folds: int = 3
    rl_random_episode_starts: bool = True
    rl_min_validation_return: float = Field(default=0.0, ge=0.0)
    rl_min_walk_forward_return: float = Field(default=0.0, ge=0.0)
    rl_min_walk_forward_sharpe: float = Field(default=0.0, ge=0.0)
    rl_max_quality_drawdown: float = Field(default=0.15, gt=0.0, le=1.0)
    rl_stress_cost_multiplier: float = Field(default=1.5, ge=1.0, le=5.0)
    rl_min_stress_cost_return: float = Field(default=0.0, ge=0.0)
    rl_min_validation_trades: int = Field(default=30, ge=1)
    rl_min_walk_forward_trades: int = Field(default=50, ge=1)
    rl_min_walk_forward_trades_per_fold: int = Field(default=5, ge=1)
    rl_min_quality_walk_forward_folds: int = Field(default=3, ge=2)
    rl_min_walk_forward_mean_exposure: float = Field(default=.02, ge=0.0, le=1.0)
    rl_min_walk_forward_median_return: float = Field(default=0.0, ge=0.0)
    rl_min_walk_forward_worst_return: float = Field(default=-.02, ge=-1.0, le=0.0)
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "forex_ai_trader"
    mongo_server_selection_timeout_ms: int = 2000
    rl_artifacts_dir: str = "./storage/models/rl"

    @property
    def artifacts_path(self) -> Path:
        path = Path(self.rl_artifacts_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def execution_allowed(self) -> bool:
        return False  # Permanent research-only safety boundary.


settings = Settings()
