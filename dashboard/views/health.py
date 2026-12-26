"""Is the system working? Runs, drift, failed LLM calls and other failures."""

import pandas as pd
import streamlit as st

import charts
from look import empty, local
from metrics import METRICS, input_label
from shape import is_test, missing_hours, observed, saved_states

tables, now = st.session_state["tables"], st.session_state["now"]
decisions, calls, failures = (
    tables[name] for name in ("agent_decisions", "agent_calls", "failures")
)
drift, actual = tables["drift_log"], observed(tables["observations"])


def when(times: pd.Series) -> list[str]:
    return [f"{local(moment):%a %d %b %H:%M}" for moment in times]


def failure_text(status: str) -> str:
    return status.replace("invalid: InvalidAnswer: ", "Answer rejected: ")


def call_name(call: pd.Series) -> str:
    agent = call["agent"].replace("_", " ")
    return f"{local(call['event_time']):%a %d %b %H:%M}, {agent}, {failure_text(call['status'])}"


st.header("System health")
day_ago = now - pd.Timedelta(hours=24)
recent_runs = 0
if not decisions.empty:
    recent_runs = decisions.loc[decisions["event_time"] > day_ago, "run_id"].nunique()
bad_calls = calls if calls.empty else calls[calls["status"] != "ok"]
cells = st.columns(4)
cells[0].metric(
    "Agent runs in 24 hours",
    f"{recent_runs} of 24",
    help="GitHub does not guarantee scheduled runs, and skips many of them.",
)
cells[1].metric(
    "Newest observation",
    "none" if actual.empty else f"{local(actual.index[-1]):%a %H:%M}",
)
cells[2].metric("Hours missing in two weeks", missing_hours(actual))
cells[3].metric("Failed LLM calls in two weeks", f"{len(bad_calls)} of {len(calls)}")

st.subheader("Drift")
st.write(
    "**Data drift** means that the weather of the last 7 days does not look like the training data "
    "of the same season. **Model drift** means that recent forecasts are worse than usual."
)
if drift.empty:
    empty("No drift check has been stored in the last two weeks.")
else:
    events = drift[drift["is_drift"]].sort_values("event_time", ascending=False)
    if events.empty:
        st.success("No drift has been found in the last two weeks.", icon=":material/check_circle:")
    else:
        st.warning(f"{len(events)} drift events in two weeks.", icon=":material/warning:")
        st.dataframe(
            {
                "Time": when(events["event_time"]),
                "Metric": [input_label(name) for name in events["metric"]],
                "Type": events["drift_type"].str.capitalize().tolist(),
                "Score": events["score"].round(2).tolist(),
                "Limit": events["threshold"].round(2).tolist(),
                "Action": events["action_taken"].tolist(),
            }
        )
    for kind, title in (("data", "Data drift"), ("model", "Model drift")):
        rows = drift[drift["drift_type"] == kind].sort_values("event_time")
        if rows.empty:
            if kind == "model":
                empty("Model drift is not measured yet. It needs 24 hours of finished forecasts.")
            continue
        newest = rows[rows["run_id"] == rows["run_id"].iloc[-1]].copy()
        newest["share"] = newest["score"] / newest["threshold"]
        st.markdown(f"**{title}, last full check: {when(newest['event_time'])[0]}**")
        st.plotly_chart(
            charts.drift_bars(newest.sort_values("share", ascending=False)),
            config=charts.CONFIG,
            theme=None,
            alt=f"Bar chart of {title.lower()} scores as a share of their limits",
        )
    st.caption(
        "The data drift score is the population stability index (PSI). Each input has its own "
        "limit: what ordinary weeks reach in the training data. Three inputs over their limit, "
        "or one drifting model, ask for an extra training run."
    )
    with st.expander("All stored checks as a table"):
        st.dataframe(
            {
                "Time": when(drift["event_time"]),
                "Metric": [input_label(name) for name in drift["metric"]],
                "Type": drift["drift_type"].tolist(),
                "Score": drift["score"].round(3).tolist(),
                "Limit": drift["threshold"].round(3).tolist(),
                "KS statistic": drift["ks_statistic"].round(3).tolist(),
                "Action": drift["action_taken"].tolist(),
            }
        )

st.subheader("Failed agent calls")
if bad_calls.empty:
    empty("No LLM call has failed in the last two weeks.")
else:
    st.write(
        "Calls to the LLM that failed, or whose answer was rejected by our checks. The next model "
        "or a fixed template took over."
    )
    bad_calls = bad_calls.sort_values("event_time", ascending=False)
    st.dataframe(
        {
            "Time": when(bad_calls["event_time"]),
            "Agent": [name.replace("_", " ").capitalize() for name in bad_calls["agent"]],
            "Model": bad_calls["model"].tolist(),
            "What went wrong": [failure_text(status) for status in bad_calls["status"]],
            "Seconds": bad_calls["latency_seconds"].round(1).tolist(),
        }
    )
if not calls.empty:
    with st.expander("Every LLM call: prompt and answer"):
        ordered = calls.sort_values(["event_time", "step"], ascending=False).reset_index(drop=True)
        chosen = st.selectbox(
            "Call",
            ordered.index,
            format_func=lambda i: call_name(ordered.loc[i]),
        )
        call = ordered.loc[chosen]
        st.caption(f"{call['model']}, {call['latency_seconds']:.1f} s, {call['status']}")
        st.markdown("**Prompt**")
        st.code(call["prompt"], language=None, wrap_lines=True)
        st.markdown("**Answer**")
        st.code(call["response"] or "(none)", language=None, wrap_lines=True)

st.subheader("All failures and fallbacks")
if failures.empty:
    empty("Nothing has failed in the last two weeks.")
else:
    failures = failures.sort_values("event_time", ascending=False)
    st.dataframe(
        {
            "Time": when(failures["event_time"]),
            "Part": failures["component"].tolist(),
            "Problem": (failures["error_type"] + ": " + failures["message"]).tolist(),
            "Used instead": failures["fallback_used"].tolist(),
            "Kind": ["Test, made on purpose" if t else "Real" for t in is_test(failures)],
        }
    )

states = saved_states(tables["forecast_ledger"])
if states:
    st.subheader("Models in use")
    models = list(states.values())[-1]["models"]
    st.dataframe(
        {
            "Metric": [METRICS[name].label for name in METRICS if name in models],
            "Model": [models[name]["name"].replace("_", " ") for name in METRICS if name in models],
            "Version": [models[name]["version"] for name in METRICS if name in models],
        }
    )
