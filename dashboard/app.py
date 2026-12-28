"""Read-only view of saved runs: python -m streamlit run dashboard/app.py"""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from storage.database import RunStore

DEFAULT_DB = Path(__file__).resolve().parents[1] / "reports" / "history.db"

st.set_page_config(page_title="AgentArena", layout="wide")
st.title("AgentArena")

store = RunStore(Path(os.environ.get("AGENTARENA_DB", DEFAULT_DB)))
runs = store.list_runs()
if not runs:
    st.info("No runs yet. Run: python -m benchmark.run")
    st.stop()

# Scores are only comparable when the task set is identical.
hashes = list(dict.fromkeys(r["task_hash"] for r in runs))
task_hash = st.selectbox("Task set", hashes) if len(hashes) > 1 else hashes[0]
runs = [r for r in runs if r["task_hash"] == task_hash]

latest: dict[str, dict] = {}
for run in runs:  # newest first
    latest.setdefault(run["agent"], run)
for column, (agent, run) in zip(st.columns(len(latest)), latest.items()):
    column.metric(agent, f"{run['passed']}/{run['total']} passed")

rows = pd.DataFrame(
    {"agent": agent, **result.model_dump()}
    for agent, run in latest.items()
    for result in store.get_results(run["id"])
)
rates = rows.groupby(["category", "agent"], as_index=False)["passed"].mean()
chart = px.bar(rates, x="category", y="passed", color="agent", barmode="group")
chart.update_yaxes(range=[0, 1], tickformat=".0%", title="pass rate")
st.plotly_chart(chart)

st.subheader("Failed tasks")
labels = {f"Run {r['id']}: {r['agent']} ({r['created_at']})": r["id"] for r in runs}
chosen = st.selectbox("Run", list(labels))
failed = [r.model_dump() for r in store.get_results(labels[chosen]) if not r.passed]
if failed:
    fields = ["task_id", "answer_correct", "tools_correct", "answer", "error"]
    st.dataframe(pd.DataFrame(failed)[fields], hide_index=True)
else:
    st.success("Every task passed.")

with st.expander("All runs"):
    st.dataframe(pd.DataFrame(runs), hide_index=True)
