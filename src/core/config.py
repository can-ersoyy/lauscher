"""Application configuration backed by config.toml, .env, and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Type

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class AppSettings(BaseSettings):
    """Runtime settings for speech-to-text, local LLM reasoning, and power management."""

    model_config = SettingsConfigDict(
        toml_file="config.toml",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Speech-to-Text (faster-whisper)
    whisper_model: str = Field(
        default="small.en",
        description="Faster-Whisper model name or local path.",
    )
    whisper_device: str = Field(
        default="cuda",
        description="Inference device for Faster-Whisper (e.g. 'cuda', 'cpu', 'auto').",
    )
    whisper_compute_type: str = Field(
        default="int8_float16",
        description="CTranslate2 compute precision (e.g. 'int8_float16', 'int8', 'float16').",
    )

    # Local LLM Reasoning
    llm_base_url: str = Field(
        default="http://127.0.0.1:11434",
        description="Base URL for the local LLM server (Ollama or OpenAI-compatible).",
    )
    llm_model: str = Field(
        default="qwen2.5:3b-instruct-q4_K_M",
        description="Local LLM model identifier sized for the 4 GB VRAM budget.",
    )
    llm_num_ctx: int = Field(
        default=4096,
        ge=512,
        description="Context window size in tokens sent to the local LLM.",
    )

    # Pipeline Scheduling & Dormant Sleep
    insight_interval_sec: float = Field(
        default=20.0,
        gt=0.0,
        description="Target interval in seconds between background insight extraction passes.",
    )
    silence_sleep_sec: float = Field(
        default=45.0,
        gt=0.0,
        description="Seconds of VAD silence before unloading models to 0 MB inference VRAM.",
    )

    # Local Persistence
    db_path: Path = Field(
        default=Path("data/lauscher.db"),
        description="SQLite database file path for transcripts, insights, and Q&A history.",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Prioritize init kwargs > env vars > .env > config.toml > secrets."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings(toml_path: Path | str | None = None) -> AppSettings:
    """Load application settings, optionally targeting an explicit TOML config file."""
    if toml_path is None:
        return AppSettings()

    class _CustomTomlSettings(AppSettings):
        model_config = SettingsConfigDict(
            toml_file=str(toml_path),
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

    return _CustomTomlSettings()
