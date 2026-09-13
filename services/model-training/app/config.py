from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_project_root(config_file: Path) -> Path:
    resolved = config_file.resolve()
    for parent in resolved.parents:
        if (parent / "services" / "model-training").is_dir():
            return parent
    # Docker copies this file to /app/app/config.py. In that layout /app is
    # both the service working directory and the correct relative-storage root.
    if len(resolved.parents) >= 2:
        return resolved.parents[1]
    return resolved.parent


PROJECT_ROOT = _resolve_project_root(Path(__file__))

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / '.env', extra="ignore")
    # Leave two logical CPUs available to the API, broker bridge and Windows.
    # start-all.ps1 applies these before native libraries load; the service
    # repeats the cap for direct/manual uvicorn launches.
    scientific_cpu_threads: int = Field(default=2, ge=1, le=64)
    torch_num_interop_threads: int = Field(default=1, ge=1, le=64)
    model_min_training_samples: int = 1000
    # Refuse a new fit when the host is already under memory pressure.  This
    # protects the always-on API/dashboard and avoids importing large
    # scientific DLLs into a nearly exhausted Windows page file.  A running
    # fit is never interrupted by this guard.
    model_min_available_memory_mb: int = Field(default=768, ge=0, le=131_072)
    # LightGBM tabular fits use materially less memory than the PyTorch
    # challengers. This lower, explicit floor lets the primary tabular lane
    # continue on a constrained host without weakening the neural guard.
    model_lightgbm_min_available_memory_mb: int = Field(
        default=256, ge=0, le=131_072
    )
    model_validation_split: float = .2
    model_test_split: float = .15
    model_purge_gap_samples: int = 4
    model_walk_forward_folds: int = 3
    # Sequence challengers need a larger initial chronological fit window so
    # rare cost-aware Buy/Sell labels are present without borrowing future
    # observations. Three causal folds remain research-only and retain the
    # locked holdout and stress test.
    model_sequence_min_walk_forward_folds: int = Field(
        default=3, ge=3, le=10
    )
    model_walk_forward_min_seeds: int = 3
    model_embargo_bars: int = 2
    model_require_walk_forward: bool = True
    # The directional head is trained against a dominant no-trade class.  A
    # signed margin lets calibration recover a well-ranked Buy/Sell candidate
    # even when P(flat) remains the largest individual class probability.
    # Selection still happens only inside each purged fold's calibration
    # window; validation and the locked holdout remain untouched.
    model_decision_threshold_min: float = Field(default=-1.0, ge=-1.0, le=0.0)
    model_decision_threshold_max: float = Field(default=0.50, ge=0.0, le=1.0)
    model_decision_threshold_steps: int = 21
    # A calibration fold can contain fewer executable opportunities than the
    # bundle-wide OOS quality minimum once the one-position-per-symbol holding
    # period is applied. In that case threshold selection uses this bounded
    # fraction of the fold's *feasible* trades. Final validation/holdout
    # activity gates remain unchanged and cannot be bypassed by this setting.
    model_threshold_min_feasible_trade_fraction: float = Field(
        default=.25, gt=0.0, le=1.0
    )
    # Bound threshold search away from the degenerate "trade every row"
    # solution.  The existing absolute minimum remains the lower side of the
    # band and this causal calibration-only rate supplies its upper side.
    model_max_validation_active_trade_rate: float = Field(
        default=0.15, gt=0.0, lt=1.0
    )
    model_min_validation_active_trades: int = 60
    model_min_test_active_trades: int = 40
    model_require_return_metrics: bool = True
    model_require_positive_validation_return: bool = True
    model_require_positive_test_return: bool = True
    model_min_test_balanced_accuracy: float = 0.0
    model_min_test_roc_auc: float = 0.55
    model_min_validation_directional_hit_rate: float = 0.52
    model_min_test_directional_hit_rate: float = 0.52
    model_min_test_sharpe: float = 0.0
    model_max_test_drawdown: float = 0.15
    model_stress_cost_multiplier: float = 1.5
    model_min_stress_test_return: float = 0.0
    model_require_outperform_trend_baseline: bool = True
    # Promotion evidence is deliberately stricter than classifier quality.
    # Every actively traded symbol and UTC session must have enough OOS trades
    # and positive net economics on stitched validation, locked holdout and
    # stressed holdout paths. No accuracy/AUC metric grants authority.
    model_require_hard_promotion_evidence: bool = True
    model_min_scope_active_trades: int = Field(default=5, ge=1, le=100_000)
    model_min_scope_net_expectancy: float = Field(default=0.0, ge=-1.0, le=1.0)
    model_min_scope_profit_factor: float = Field(default=1.0, ge=0.0, le=100.0)
    model_min_feature_stability_records: int = Field(default=3, ge=1, le=1_000)
    model_min_feature_ablation_count: int = Field(default=1, ge=1, le=100)
    model_min_selection_trial_count: int = Field(default=4, ge=4, le=512)
    model_max_probability_of_backtest_overfitting: float = Field(
        default=0.50,
        ge=0.0,
        lt=1.0,
    )
    model_min_deflated_sharpe_probability: float = Field(
        default=0.95,
        gt=0.0,
        le=1.0,
    )
    # Separate research-only event classifier / Stage A: can the fully
    # matured five-minute path contain an unambiguous cost-aware 2R
    # opportunity? Legacy IMPULSE_* environment names remain compatible. The
    # classifier is never a direction source or an execution authority.
    model_impulse_min_validation_roc_auc: float = Field(default=0.55, ge=0.5, le=1)
    model_impulse_min_test_roc_auc: float = Field(default=0.57, ge=0.5, le=1)
    model_impulse_min_average_precision_lift: float = Field(default=0.02, ge=0, le=1)
    model_impulse_min_test_positive_samples: int = Field(default=20, ge=1, le=1_000_000)
    # TabM is an opt-in research challenger.  These bounded defaults can be
    # overridden through environment variables without changing the API
    # contract or granting the model execution authority.
    model_tabm_epochs: int = Field(default=24, ge=1, le=500)
    model_tabm_batch_size: int = Field(default=256, ge=2, le=65_536)
    model_tabm_learning_rate: float = Field(default=0.002, gt=0, le=0.1)
    model_tabm_weight_decay: float = Field(default=0.00001, ge=0, le=0.1)
    model_tabm_ensemble_size: int = Field(default=8, ge=1, le=64)
    model_tabm_n_blocks: int = Field(default=2, ge=1, le=8)
    model_tabm_d_block: int = Field(default=128, ge=4, le=1_024)
    model_tabm_dropout: float = Field(default=0.1, ge=0, lt=1)
    model_tabm_class_weight: Literal["balanced", "sqrt_balanced"] = (
        "sqrt_balanced"
    )
    model_tabm_device: Literal["auto", "cpu", "cuda"] = "auto"
    model_tabm_num_threads: int = Field(default=2, ge=1, le=64)
    # Causal TCN is also research-only. Sequence construction happens in the
    # trainer and all normalization statistics are fitted inside each fold.
    model_tcn_sequence_length: int = Field(default=64, ge=2, le=4_096)
    model_tcn_cadence_seconds: int = Field(default=60, ge=1, le=86_400)
    model_tcn_hidden_channels: int = Field(default=32, ge=4, le=2_048)
    model_tcn_levels: int = Field(default=5, ge=1, le=12)
    model_tcn_kernel_size: int = Field(default=3, ge=2, le=15)
    model_tcn_dropout: float = Field(default=0.1, ge=0, lt=1)
    model_tcn_epochs: int = Field(default=20, ge=1, le=2_000)
    model_tcn_batch_size: int = Field(default=256, ge=2, le=65_536)
    model_tcn_learning_rate: float = Field(default=0.001, gt=0, le=0.1)
    model_tcn_weight_decay: float = Field(default=0.00001, ge=0, le=0.1)
    model_tcn_class_weight: Literal["balanced", "sqrt_balanced"] = (
        "sqrt_balanced"
    )
    model_tcn_device: Literal["auto", "cpu", "cuda"] = "auto"
    model_tcn_num_threads: int = Field(default=2, ge=1, le=64)
    # Optional causal denoising pretraining and bounded multi-task loss for
    # sequence challengers.  Zero epochs preserves the previous supervised
    # behaviour exactly; when enabled, every fold pretrains only on its own
    # training slice before supervised fitting.
    model_sequence_pretrain_epochs: int = Field(default=0, ge=0, le=500)
    model_sequence_pretrain_mask_ratio: float = Field(
        default=0.15,
        gt=0,
        le=0.75,
    )
    model_sequence_auxiliary_loss_weight: float = Field(
        default=0.35,
        ge=0,
        le=2,
    )
    model_patchtst_patch_length: int = Field(default=8, ge=2, le=1_024)
    model_patchtst_patch_stride: int = Field(default=4, ge=1, le=1_024)
    model_patchtst_d_model: int = Field(default=32, ge=4, le=2_048)
    model_patchtst_n_heads: int = Field(default=4, ge=1, le=64)
    model_patchtst_encoder_layers: int = Field(default=2, ge=1, le=12)
    model_patchtst_feedforward_multiplier: int = Field(default=2, ge=1, le=16)
    model_patchtst_dropout: float = Field(default=0.1, ge=0, lt=1)
    model_patchtst_epochs: int = Field(default=20, ge=1, le=2_000)
    model_patchtst_batch_size: int = Field(default=256, ge=2, le=65_536)
    model_patchtst_learning_rate: float = Field(default=0.001, gt=0, le=0.1)
    model_patchtst_weight_decay: float = Field(default=0.00001, ge=0, le=0.1)
    model_patchtst_class_weight: Literal[
        "balanced", "sqrt_balanced"
    ] = "sqrt_balanced"
    model_patchtst_device: Literal["auto", "cpu", "cuda"] = "auto"
    model_patchtst_num_threads: int = Field(default=2, ge=1, le=64)
    # Native PyTorch diagonal state-space challenger.  This deliberately has
    # no external Mamba dependency and remains portable on CPU-only Windows.
    model_ssm_d_model: int = Field(default=32, ge=4, le=2_048)
    model_ssm_d_state: int = Field(default=32, ge=4, le=2_048)
    model_ssm_layers: int = Field(default=2, ge=1, le=12)
    model_ssm_feedforward_multiplier: int = Field(default=2, ge=1, le=16)
    model_ssm_dropout: float = Field(default=0.1, ge=0, lt=1)
    model_ssm_epochs: int = Field(default=20, ge=1, le=2_000)
    model_ssm_batch_size: int = Field(default=256, ge=2, le=65_536)
    model_ssm_learning_rate: float = Field(default=0.001, gt=0, le=0.1)
    model_ssm_weight_decay: float = Field(default=0.00001, ge=0, le=0.1)
    model_ssm_class_weight: Literal[
        "balanced", "sqrt_balanced"
    ] = "sqrt_balanced"
    model_ssm_device: Literal["auto", "cpu", "cuda"] = "auto"
    model_ssm_num_threads: int = Field(default=2, ge=1, le=64)
    # Frozen multilingual sentence encoder for the local news-understanding
    # model. The task heads are trained locally; the encoder is loaded from a
    # pre-downloaded cache and never receives execution authority.
    news_language_multilingual_encoder_enabled: bool = True
    news_language_embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    news_language_encoder_batch_size: int = Field(
        default=16,
        ge=1,
        le=256,
    )
    news_language_encoder_max_tokens: int = Field(
        default=192,
        ge=32,
        le=512,
    )
    news_language_embedding_weight: float = Field(
        default=1.5,
        gt=0,
        le=10,
    )
    model_artifacts_dir: str = "./storage/models"
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "forex_ai_trader"
    @property
    def artifacts_path(self) -> Path:
        path = Path(self.model_artifacts_dir)
        if not path.is_absolute(): path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path
settings = Settings()
