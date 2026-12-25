"""HTTP requests with timeouts, retries and secret redaction."""

import re
import time

import requests

from aabohawa.config import load_config

RETRY_STATUSES = {429, 500, 502, 503, 504}
_SECRET_PARAMS = re.compile(r"\b(appid|token|apikey|api_key|key)=[^&\s\"')]+", re.IGNORECASE)


class ApiError(Exception):
    """A request that failed. The message never contains secrets."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def redact(text: str) -> str:
    """Hide the values of secret query parameters."""
    return _SECRET_PARAMS.sub(r"\1=***", text)


def get_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    """GET a JSON document, retrying temporary failures with exponential backoff."""
    settings = load_config()["http"]
    attempts = settings["max_attempts"]

    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url, params=params, headers=headers, timeout=settings["timeout_seconds"]
            )
        except requests.RequestException as exc:
            error = ApiError(redact(f"{type(exc).__name__}: {exc}"))
        else:
            if response.ok:
                try:
                    return response.json()
                except ValueError:
                    raise ApiError("Response is not valid JSON", response.status_code) from None
            error = ApiError(
                redact(f"HTTP {response.status_code}: {response.text[:200]}"),
                response.status_code,
            )
            if response.status_code not in RETRY_STATUSES:
                raise error
        if attempt < attempts:
            time.sleep(settings["backoff_seconds"] * 2 ** (attempt - 1))
    raise error
