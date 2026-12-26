"""LLM calls with fallbacks, checks and logging.

Order of attempts: the main model, the main model once more, the second model, and then a
fixed template that always works. Every answer is checked before it is used.
"""

import json
import re
import time
from collections.abc import Callable

import requests

from aabohawa.agents.logbook import Logbook
from aabohawa.config import get_secret, load_config

# A time such as 18:00, or a number such as 7 or 7.5.
NUMBER = re.compile(r"\d+:\d+|\d+(?:\.\d+)?")
# Names that contain digits but are not values.
NAMES = re.compile(r"PM\s?2\.5|PM\s?10|CO2|NO2|SO2|O3", re.IGNORECASE)


class InvalidAnswer(Exception):
    """The model answered, but the answer cannot be used."""


def numbers_in(text: str) -> set[str]:
    """Return every number and time in a text, in one form: 7.0 and 7 are the same."""
    found = NUMBER.findall(NAMES.sub("", text))
    return {item if ":" in item else f"{float(item):g}" for item in found}


def check_texts(texts: dict[str, str], facts: dict) -> None:
    """Raise InvalidAnswer unless every text is filled in and uses only supplied numbers."""
    allowed = numbers_in(json.dumps(facts, ensure_ascii=False))
    for name, text in texts.items():
        if not isinstance(text, str) or not text.strip():
            raise InvalidAnswer(f"{name} is empty")
        invented = numbers_in(text) - allowed
        if invented:
            raise InvalidAnswer(f"{name} has numbers that were not supplied: {sorted(invented)}")


def text_schema(fields: list[str]) -> dict:
    """A JSON schema for an object with these text fields, all required."""
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in fields},
        "required": fields,
        "additionalProperties": False,
    }


class Writer:
    """Turns facts into text with an LLM, or with a template if that fails."""

    def __init__(self, logbook: Logbook, enabled: bool = True):
        self.logbook = logbook
        self.enabled = enabled
        self.settings = load_config()["groq"]

    def write(
        self,
        agent: str,
        instructions: str,
        facts: dict,
        schema: dict,
        check: Callable[[dict], None],
        template: Callable[[], dict],
    ) -> tuple[dict, str]:
        """Return the texts and who wrote them: a model name or "template"."""
        if self.enabled:
            main, second = self.settings["primary_model"], self.settings["fallback_model"]
            attempts = [(main, "the same model again"), (main, second), (second, "template")]
            for model, next_step in attempts:
                answer = self._attempt(agent, model, instructions, facts, schema, check, next_step)
                if answer is not None:
                    return answer, model
        return template(), "template"

    def _attempt(self, agent, model, instructions, facts, schema, check, next_step) -> dict | None:
        prompt = f"{instructions}\n\nFacts:\n{json.dumps(facts, ensure_ascii=False, indent=1)}"
        started = time.monotonic()
        text = ""
        try:
            text = self._request(model, prompt, schema)
            answer = json.loads(text)
            check(answer)
        except (requests.RequestException, InvalidAnswer, ValueError, KeyError, TypeError) as exc:
            status = "invalid" if text else "failed"
            message = f"{type(exc).__name__}: {exc}"
            seconds = time.monotonic() - started
            self.logbook.call(agent, model, prompt, text, seconds, f"{status}: {message[:300]}")
            self.logbook.fail(f"{agent}/{model}", type(exc).__name__, str(exc), next_step)
            return None
        self.logbook.call(agent, model, prompt, text, time.monotonic() - started, "ok")
        return answer

    def _request(self, model: str, prompt: str, schema: dict) -> str:
        key = get_secret("GROQ_API_KEY")
        if key is None:
            raise requests.RequestException("GROQ_API_KEY is not set")
        response = requests.post(
            f"{self.settings['base_url']}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.settings["temperature"],
                "max_completion_tokens": self.settings["max_completion_tokens"],
                "reasoning_effort": "low",
                "include_reasoning": False,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
            },
            timeout=self.settings["timeout_seconds"],
        )
        if not response.ok:
            raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:200]}")
        return response.json()["choices"][0]["message"]["content"] or ""
