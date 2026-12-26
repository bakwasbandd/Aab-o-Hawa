"""Collects everything the agents do in one run, to be stored together at the end."""

import logging
from dataclasses import asdict, dataclass, field

import pandas as pd

from aabohawa.feature_pipeline import Failure

log = logging.getLogger(__name__)


@dataclass
class Logbook:
    run_id: str
    decisions: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)  # how long each agent took

    def decide(self, agent: str, decision: str, inputs: str, reason: str) -> None:
        log.info("%s: %s (%s)", agent, decision, reason)
        self.decisions.append(
            {"agent": agent, "decision": decision, "inputs_summary": inputs, "reason": reason}
        )

    def call(self, agent: str, model: str, prompt: str, response: str, seconds: float, status: str):
        log.info("%s: %s answered in %.1f s: %s", agent, model, seconds, status)
        self.calls.append(
            {
                "agent": agent,
                "model": model,
                "prompt": prompt,
                "response": response,
                "latency_seconds": float(seconds),
                "status": status,
            }
        )

    def fail(self, component: str, error_type: str, message: str, fallback: str) -> None:
        log.warning("%s failed: %s: %s. Using: %s", component, error_type, message, fallback)
        # The table has one row per run and component, so repeated failures get a number.
        same = sum(f.component.split(" #")[0] == component for f in self.failures)
        name = f"{component} #{same + 1}" if same else component
        self.failures.append(Failure(name, error_type, message[:500], fallback))

    def tables(self) -> dict[str, pd.DataFrame]:
        """Return the rows to store. Empty logs are left out."""
        now = pd.Timestamp.now("UTC").floor("s")
        logs = {
            "agent_decisions": self.decisions,
            "agent_calls": self.calls,
            "failures": [asdict(failure) for failure in self.failures],
        }
        tables = {}
        for name, rows in logs.items():
            if rows:
                table = pd.DataFrame(rows)
                table.insert(0, "run_id", self.run_id)
                table.insert(1, "event_time", now)
                if name != "failures":
                    table.insert(2, "step", range(1, len(rows) + 1))
                tables[name] = table
        return tables
