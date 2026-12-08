"""Imaging model tool: example of wrapping an image-analysis model as an agent tool.

A common pattern is for the agent to pass a study or accession ID. The tool calls a model service,
which retrieves the image itself, so no image bytes pass through the chat or the LLM.

Nothing here reads pixels or runs a model. The results are fixed so that the example is repeatable.
This is not a clinical model. The data is synthetic.

Only the standard library is used. Packages such as torch, cv2 or Pillow need to be available in
the tool's runtime, with pinned versions, before a tool that imports them can be imported.
"""
from ibm_watsonx_orchestrate.agent_builder.tools import tool

MODEL_VERSION = "workshop-imaging-standin-v1"
DISCLAIMER = (
    "Decision support only. Synthetic workshop stand-in, not a clinical imaging model. "
    "Clinician judgement and radiologist review apply."
)

SYNTHETIC_STUDIES = {
    "SYN-CXR-0001": {"modality": "Chest X-ray", "finding": "No acute abnormality", "confidence": 0.94, "flag_for_review": False},
    "SYN-CXR-0002": {"modality": "Chest X-ray", "finding": "Possible right lower lobe opacity", "confidence": 0.81, "flag_for_review": True},
    "SYN-CT-0003": {"modality": "CT chest", "finding": "Stable 6 mm nodule, unchanged from prior", "confidence": 0.88, "flag_for_review": False},
}


def lookup_study(study_id: str) -> dict:
    """Study lookup, kept separate from the @tool wrapper so that it is easy to test."""
    study = SYNTHETIC_STUDIES.get(study_id.strip().upper())
    if study is None:
        return {
            "error": f"Study '{study_id}' not found. Valid synthetic IDs: {', '.join(sorted(SYNTHETIC_STUDIES))}",
            "model_version": MODEL_VERSION,
        }
    return {"study_id": study_id.strip().upper(), **study, "model_version": MODEL_VERSION, "disclaimer": DISCLAIMER}


@tool(name="analyze_study_by_id")
def analyze_study_by_id(study_id: str) -> dict:
    """Runs the imaging model on a stored imaging study identified by its study ID.

    Use this when the user gives a study ID or accession number (for example SYN-CXR-0002) and asks
    for the imaging model result. Never describe or interpret an image yourself.

    Args:
        study_id (str): The imaging study or accession ID.

    Returns:
        dict: modality, finding, confidence, flag_for_review, model_version and a disclaimer.
    """
    return lookup_study(study_id)
