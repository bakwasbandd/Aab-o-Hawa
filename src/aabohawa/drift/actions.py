"""What happens after drift is found: tell the team, and ask for training."""

import os

import requests

from aabohawa.config import get_secret, load_config

TIMEOUT_SECONDS = 20


class ActionFailed(Exception):
    """A message or a request could not be sent. Never contains secrets."""


def notify_team(text: str) -> bool:
    """Send a message to the Discord or Slack webhook. Return False if none is set."""
    url = get_secret("NOTIFY_WEBHOOK_URL")
    if url is None:
        return False
    # Discord calls the text "content", and Slack calls it "text".
    field = "content" if "discord" in url else "text"
    try:
        response = requests.post(url, json={field: text[:1900]}, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        # The exception text contains the webhook address, which is a secret.
        raise ActionFailed(type(exc).__name__) from None
    if not response.ok:
        raise ActionFailed(f"HTTP {response.status_code}")
    return True


def request_training(reason: str) -> bool:
    """Start the training workflow. Return False when not running on GitHub Actions."""
    repository, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
    if not repository or not token:
        return False
    workflow = load_config()["drift"]["training_workflow"]
    try:
        response = requests.post(
            f"https://api.github.com/repos/{repository}/actions/workflows/{workflow}/dispatches",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": reason[:200]}},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise ActionFailed(type(exc).__name__) from None
    if not response.ok:
        raise ActionFailed(f"HTTP {response.status_code}: {response.text[:200]}")
    return True
