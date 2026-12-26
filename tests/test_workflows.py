"""The code and the workflow files depend on each other. These tests keep them in step."""

import pytest
import yaml

from aabohawa.config import ROOT, load_config

FOLDER = ROOT / ".github" / "workflows"


def read(name):
    # BaseLoader keeps the key "on" as text. The normal loader turns it into True.
    return yaml.load((FOLDER / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_the_drift_agent_can_start_the_training_workflow():
    training = read(load_config()["drift"]["training_workflow"])
    assert "reason" in training["on"]["workflow_dispatch"]["inputs"]
    assert read("hourly.yml")["permissions"]["actions"] == "write"


@pytest.mark.parametrize("name", ["hourly.yml", "training.yml", "backfill.yml"])
def test_workflows_that_write_data_wait_for_each_other(name):
    assert read(name)["concurrency"] == {
        "group": "feature-store-writes",
        "cancel-in-progress": "false",
        "queue": "max",
    }
