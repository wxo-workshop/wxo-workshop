"""Cohort analysis tool: example of running data analysis in code instead of in the LLM.

The agent does not do arithmetic on patient rows. It calls a tool, the tool does the calculation
in code, and the agent explains the numbers it gets back. The LLM never sees individual rows.

The cohort is 1,000 synthetic patients generated with a fixed seed, so every run gives the same
numbers. Nothing here is real data and nothing is clinically meaningful. A production tool would
have `load_cohort()` query a data store or read a de-identified extract.

Only the standard library is used (see imaging_model_tool.py for the reason).
"""
import random
from typing import Literal

from ibm_watsonx_orchestrate.agent_builder.tools import tool

DATASET_VERSION = "workshop-synthetic-cohort-v1"
MIN_GROUP_SIZE = 10
GROUPINGS = ("biomarker_trend", "prior_relapses", "adherence_band", "age_band")


def load_cohort(n: int = 1000, seed: int = 42) -> list:
    """Builds the synthetic cohort. Each row is one fictional patient."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        age = rng.randint(30, 85)
        prior = rng.choice([0, 0, 0, 1, 1, 2, 3])
        trend = rng.choice(["rising", "stable", "stable", "falling"])
        adherence = min(100, max(20, int(rng.gauss(78, 18))))
        risk = 0.06 + 0.10 * prior + {"rising": 0.18, "stable": 0.0, "falling": -0.04}[trend]
        risk += 0.002 * (100 - adherence) + (0.04 if age >= 65 else 0.0)
        relapsed = rng.random() < min(0.95, max(0.02, risk))
        rows.append({"patient": f"SYN-P{i:04d}", "age": age, "prior_relapses": prior,
                     "biomarker_trend": trend, "adherence_pct": adherence, "relapsed_12m": relapsed})
    return rows


def _group_key(row: dict, group_by: str) -> str:
    if group_by == "adherence_band":
        a = row["adherence_pct"]
        return "GOOD (80+)" if a >= 80 else "PARTIAL (60-79)" if a >= 60 else "POOR (<60)"
    if group_by == "age_band":
        return "65 and over" if row["age"] >= 65 else "under 65"
    if group_by == "prior_relapses":
        return "3 or more" if row["prior_relapses"] >= 3 else str(row["prior_relapses"])
    return str(row[group_by])


def summarize_cohort(group_by: str) -> dict:
    """Cohort summary, kept separate from the @tool wrapper so that it is easy to test."""
    if group_by not in GROUPINGS:
        return {"error": f"Unknown grouping '{group_by}'. Choose one of: {', '.join(GROUPINGS)}",
                "dataset_version": DATASET_VERSION}
    rows = load_cohort()
    buckets: dict = {}
    for row in rows:
        buckets.setdefault(_group_key(row, group_by), []).append(row["relapsed_12m"])
    groups = []
    for name in sorted(buckets):
        outcomes = buckets[name]
        entry = {"group": name, "patients": len(outcomes), "relapses": sum(outcomes),
                 "relapse_rate_pct": round(100 * sum(outcomes) / len(outcomes), 1)}
        if len(outcomes) < MIN_GROUP_SIZE:
            entry["caution"] = f"Fewer than {MIN_GROUP_SIZE} patients. Too small to interpret."
        groups.append(entry)
    overall = sum(r["relapsed_12m"] for r in rows)
    return {
        "grouped_by": group_by,
        "total_patients": len(rows),
        "overall_relapse_rate_pct": round(100 * overall / len(rows), 1),
        "groups": groups,
        "dataset_version": DATASET_VERSION,
        "disclaimer": "Synthetic data. Descriptive counts only, no statistical testing, not a clinical finding.",
    }


@tool(name="analyze_cohort")
def analyze_cohort(
    group_by: Literal["biomarker_trend", "prior_relapses", "adherence_band", "age_band"],
) -> dict:
    """Compares 12-month relapse rates across groups in the clinic's synthetic follow-up cohort.

    Use this when the user asks how relapse rates differ by biomarker trend, number of prior
    relapses, adherence band or age band. Never calculate rates yourself and never invent counts.

    Args:
        group_by (str): How to split the cohort. One of: biomarker_trend, prior_relapses,
            adherence_band, age_band.

    Returns:
        dict: total_patients, overall_relapse_rate_pct and, per group, patients, relapses and
        relapse_rate_pct (with a caution for very small groups), plus a disclaimer.
    """
    return summarize_cohort(group_by)
