"""Backend service settings loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Regime-Aware Quant Platform API"
    api_prefix: str = "/api/v1"
    data_dir: str = "./data"
    artifacts_dir: str = "./artifacts"
    database_url: str = "sqlite:///./backend/quant_platform.db"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
