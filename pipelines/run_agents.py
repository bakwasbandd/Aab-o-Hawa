"""Run the agent graph once: forecast, alerts, weather report and drift check.

Usage: python pipelines/run_agents.py [--no-llm] [--dry-run]

--no-llm   write alerts and reports with the templates only
--dry-run  store nothing, send nothing and start no training
"""

import argparse
import logging
import uuid

import pandas as pd

from aabohawa.agents.graph import Services, build_graph
from aabohawa.agents.llm import Writer
from aabohawa.agents.logbook import Logbook
from aabohawa.drift.actions import notify_team, request_training
from aabohawa.store.hopsworks_store import FeatureStore, connect
from aabohawa.store.model_registry import ModelRegistry

log = logging.getLogger("run_agents")


def do_nothing(text: str) -> bool:
    log.info("dry run, not sent: %s", text)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-llm", action="store_true", help="use the templates only")
    parser.add_argument("--dry-run", action="store_true", help="store and send nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    project = connect()
    logbook = Logbook(run_id=uuid.uuid4().hex[:12])
    services = Services(
        store=FeatureStore(project),
        registry=ModelRegistry(project),
        writer=Writer(logbook, enabled=not args.no_llm),
        logbook=logbook,
        notify=do_nothing if args.dry_run else notify_team,
        request_training=do_nothing if args.dry_run else request_training,
        save=not args.dry_run,
    )
    now = pd.Timestamp.now("UTC").floor("h")
    log.info("run %s at %s", logbook.run_id, now)
    result = build_graph().invoke({"run_id": logbook.run_id, "now": now}, context=services)

    if "forecast" in result:
        shown = result["forecast"].iloc[[0, 5, 11, 17, 23]].round(1)
        log.info("forecast:\n%s", shown.to_string())
    for alert in result["new_alerts"]:
        for audience, message in alert["messages"].items():
            log.info("%s for %s: %s", alert["id"], audience, message)
    for section, text in result.get("report", {}).items():
        log.info("report %s: %s", section, text)


if __name__ == "__main__":
    main()
