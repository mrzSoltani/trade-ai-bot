from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_project_root(config_file: Path) -> Path:
    resolved = config_file.resolve()
    for parent in resolved.parents:
        if (parent / "services" / "model-inference").is_dir():
            return parent
    # Docker copies this file to /app/app/config.py. In that layout /app is
    # both the service working directory and the correct relative-storage root.
    if len(resolved.parents) >= 2:
        return resolved.parents[1]
    return resolved.parent


PROJECT_ROOT = _resolve_project_root(Path(__file__))

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / '.env', extra="ignore")
    model_artifacts_dir: str = "./storage/models"
    @property
    def artifact_path(self) -> Path:
        path = Path(self.model_artifacts_dir)
        return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
settings = Settings()
