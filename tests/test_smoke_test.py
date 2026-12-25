import importlib.util

from aabohawa.config import ROOT, MissingSecret

spec = importlib.util.spec_from_file_location("smoke_test", ROOT / "pipelines" / "smoke_test.py")
smoke_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke_test)


def test_missing_key_is_skipped_not_passed(monkeypatch):
    def no_secret(name):
        raise MissingSecret(name)

    monkeypatch.setattr(smoke_test, "require_secret", no_secret)
    assert smoke_test.run_check("Groq", smoke_test.check_groq, True).status == "SKIP"


def test_coverage_reports_empty_variables_as_not_available():
    hourly = {"time": ["a", "b"], "uv_index": [None, None], "rain": [0.0, None], "temp": [1, 2]}
    text = smoke_test.describe_coverage("x", hourly)
    assert "complete: temp" in text
    assert "rain (1/2)" in text
    assert "NOT AVAILABLE: uv_index" in text
