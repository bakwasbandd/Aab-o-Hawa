from zoneinfo import ZoneInfo

import pytest

from aabohawa.config import SECRET_NAMES, get_secret, load_config


def test_city_settings_are_valid():
    city = load_config()["city"]
    assert -90 <= city["latitude"] <= 90
    assert -180 <= city["longitude"] <= 180
    ZoneInfo(city["timezone"])


def test_empty_secret_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "  ")
    assert get_secret("GROQ_API_KEY") is None


def test_unknown_secret_name_is_rejected():
    with pytest.raises(KeyError):
        get_secret("NOT_A_SECRET")


def test_env_example_lists_every_secret():
    from aabohawa.config import ROOT

    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert all(f"{name}=" in text for name in SECRET_NAMES)
