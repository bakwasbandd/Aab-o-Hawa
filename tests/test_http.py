import pytest
import requests

from aabohawa.ingest import http


class FakeResponse:
    def __init__(self, status_code, body=None, text=""):
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = text
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body


@pytest.fixture
def fake_get(monkeypatch):
    """Replay a list of responses or exceptions, and count the calls."""
    monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
    calls = []

    def install(*outcomes):
        def get(url, **kwargs):
            outcome = outcomes[len(calls)]
            calls.append(url)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(http.requests, "get", get)
        return calls

    return install


def test_temporary_error_is_retried(fake_get):
    calls = fake_get(FakeResponse(503), FakeResponse(200, {"ok": 1}))
    assert http.get_json("https://example.test") == {"ok": 1}
    assert len(calls) == 2


def test_client_error_is_not_retried(fake_get):
    calls = fake_get(FakeResponse(401, text="bad key"))
    with pytest.raises(http.ApiError) as error:
        http.get_json("https://example.test")
    assert error.value.status == 401
    assert len(calls) == 1


def test_gives_up_after_max_attempts_without_leaking_the_key(fake_get):
    failure = requests.ConnectionError("failed: /data?lat=1&appid=SECRET123&x=2")
    calls = fake_get(failure, failure, failure)
    with pytest.raises(http.ApiError) as error:
        http.get_json("https://example.test")
    assert len(calls) == 3
    assert "SECRET123" not in str(error.value)
    assert "appid=***" in str(error.value)


def test_invalid_json_is_an_api_error(fake_get):
    fake_get(FakeResponse(200))
    with pytest.raises(http.ApiError):
        http.get_json("https://example.test")
