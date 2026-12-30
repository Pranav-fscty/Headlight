from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables, for example HEADLIGHT_DEVICE=cuda."""

    model_config = SettingsConfigDict(env_prefix="HEADLIGHT_")

    model_name: str = "openai-community/gpt2"
    device: Literal["cpu", "cuda"] = "cpu"


settings = Settings()
