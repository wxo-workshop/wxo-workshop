"""Relapse risk tool: example of wrapping an existing ML model as an agent tool.

The scoring is a toy logistic function with made-up coefficients, so the example is deterministic.
A production tool would call a hosted model endpoint instead, with credentials supplied by an
Orchestrate connection rather than stored in the code.

Not clinically validated. Synthetic. Do not use with real patient data.
"""
import math
from typing import Literal

from ibm_watsonx_orchestrate.agent_builder.tools import tool

MODEL_VERSION = "workshop-toy-v1"

BIOMARKER_WEIGHT = {"rising": 1.2, "stable": 0.0, "falling": -0.8}


def validate_inputs(
    age: int,
    months_since_remission: int,
    prior_relapses: int,
    biomarker_trend: str,
    adherence_pct: int,
) -> list:
    """Returns a list of problems with the inputs. Empty list means the inputs are usable.

    An LLM is not a reliable place to enforce clinical ranges. A tool is ordinary code, so it
    rejects an impossible value every time.
    """
    problems = []
    if not 0 <= age <= 120:
        problems.append("age must be between 0 and 120 years")
    if not 0 <= months_since_remission <= 600:
        problems.append("months_since_remission must be between 0 and 600")
    if not 0 <= prior_relapses <= 20:
        problems.append("prior_relapses must be between 0 and 20")
    if biomarker_trend not in BIOMARKER_WEIGHT:
        problems.append("biomarker_trend must be one of: rising, stable, falling")
    if not 0 <= adherence_pct <= 100:
        problems.append("adherence_pct must be between 0 and 100")
    return problems


def score_relapse_risk(
    age: int,
    months_since_remission: int,
    prior_relapses: int,
    biomarker_trend: str,
    adherence_pct: int,
) -> dict:
    """Scoring logic, kept separate from the @tool wrapper so that it is easy to test."""
    problems = validate_inputs(age, months_since_remission, prior_relapses, biomarker_trend, adherence_pct)
    if problems:
        return {
            "error": "Invalid input, no risk was calculated: " + "; ".join(problems) + ".",
            "model_version": MODEL_VERSION,
        }
    logit = (
        -2.5
        + 0.7 * prior_relapses
        - 0.04 * months_since_remission
        + BIOMARKER_WEIGHT[biomarker_trend]
        + 0.03 * (100 - adherence_pct)
        + (0.3 if age >= 65 else 0.0)
    )
    probability = 1 / (1 + math.exp(-logit))

    if probability < 0.25:
        band = "LOW"
    elif probability <= 0.60:
        band = "MODERATE"
    else:
        band = "HIGH"

    drivers = []
    if prior_relapses >= 2:
        drivers.append("2 or more prior relapses")
    if biomarker_trend == "rising":
        drivers.append("rising biomarker trend")
    if adherence_pct < 80:
        drivers.append("medication adherence below 80%")
    if months_since_remission < 6:
        drivers.append("less than 6 months since remission")
    if age >= 65:
        drivers.append("age 65 or older")

    return {
        "relapse_probability": round(probability, 2),
        "risk_band": band,
        "key_drivers": drivers,
        "model_version": MODEL_VERSION,
        "disclaimer": "Decision support only. Synthetic workshop model. Clinician judgement applies.",
    }


@tool(name="predict_relapse_risk")
def predict_relapse_risk(
    age: int,
    months_since_remission: int,
    prior_relapses: int,
    biomarker_trend: Literal["rising", "stable", "falling"],
    adherence_pct: int,
) -> dict:
    """Estimates the relapse risk band for a patient in remission using the relapse risk model.

    Use this whenever the user asks for a relapse risk, relapse probability or risk band.
    Never estimate the risk yourself. Ask the user for any missing input before calling.

    Args:
        age (int): Patient age in years.
        months_since_remission (int): Whole months since remission was documented.
        prior_relapses (int): Number of relapses before this remission.
        biomarker_trend (str): Recent biomarker trend. One of: rising, stable, falling.
        adherence_pct (int): Medication adherence over the last 3 months, 0 to 100.

    Returns:
        dict: relapse_probability (0-1), risk_band (LOW, MODERATE or HIGH), key_drivers,
        model_version and a disclaimer.
    """
    return score_relapse_risk(
        age, months_since_remission, prior_relapses, biomarker_trend, adherence_pct
    )
