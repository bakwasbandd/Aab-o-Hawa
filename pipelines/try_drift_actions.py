"""Test what happens after drift is found: tell the team, and start the training workflow.

Usage: python pipelines/try_drift_actions.py

No drift is needed. Both messages say that this is a test. It only works on GitHub Actions, where
the "Drift test" workflow runs it.
"""

import sys

from aabohawa.drift.actions import ActionFailed, notify_team, request_training

TEXT = "TEST: checking the drift actions. No drift was found."


def main() -> int:
    failed = 0
    for name, action in (("team alert", notify_team), ("training request", request_training)):
        try:
            result = "sent" if action(TEXT) else "not sent: a setting is missing"
        except ActionFailed as exc:
            result = f"failed: {exc}"
        print(f"{name}: {result}")
        failed += result != "sent"
    return min(failed, 1)


if __name__ == "__main__":
    sys.exit(main())
