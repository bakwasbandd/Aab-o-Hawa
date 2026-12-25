"""Load settings from config/config.yaml and secrets from the environment."""

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
SECRET_NAMES = (
    "OPENWEATHER_API_KEY",
    "AQICN_TOKEN",
    "HOPSWORKS_API_KEY",
    "HOPSWORKS_PROJECT",
    "GROQ_API_KEY",
    "NOTIFY_WEBHOOK_URL",
)


class MissingSecret(Exception):
    """A secret that is needed is not set."""


@lru_cache
def load_config() -> dict:
    """Return the project configuration."""
    with open(ROOT / "config" / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_secret(name: str) -> str | None:
    """Return a secret from the environment or .env, or None if it is not set."""
    if name not in SECRET_NAMES:
        raise KeyError(f"Unknown secret: {name}")
    load_dotenv(ROOT / ".env")
    return os.getenv(name, "").strip() or None


def require_secret(name: str) -> str:
    """Return a secret, or raise MissingSecret if it is not set."""
    value = get_secret(name)
    if value is None:
        raise MissingSecret(f"{name} is not set")
    return value
