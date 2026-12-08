"""Local self-test for the workshop files. No Orchestrate server or login is needed.

Run from the repository root:   python lab/test_assets.py

It checks that the tools return the expected results and that the agent, control and knowledge
base files are valid for the installed ADK.
The LangGraph checks run only if the optional `langgraph` package is installed.
"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__ out of lab/demo/langgraph_agent, which is packaged on import

import yaml

LAB = Path(__file__).parent
sys.path.insert(0, str(LAB / "tools"))

from ibm_watsonx_orchestrate.agent_builder.agents import Agent  # noqa: E402
from ibm_watsonx_orchestrate.agent_builder.knowledge_bases.knowledge_base import KnowledgeBase  # noqa: E402

import cohort_analysis_tool  # noqa: E402
import imaging_model_tool  # noqa: E402
import relapse_risk_tool  # noqa: E402

failures = []


def check(name, condition):
    print(("PASS  " if condition else "FAIL  ") + name)
    if not condition:
        failures.append(name)


# Risk tool
low = relapse_risk_tool.score_relapse_risk(45, 24, 0, "falling", 95)
mid = relapse_risk_tool.score_relapse_risk(58, 6, 2, "stable", 75)
high = relapse_risk_tool.score_relapse_risk(72, 3, 3, "rising", 55)
check("risk tool: LOW case", low["risk_band"] == "LOW")
check("risk tool: MODERATE case", mid["risk_band"] == "MODERATE")
check("risk tool: HIGH case", high["risk_band"] == "HIGH")
check("risk tool: HIGH drivers listed", "rising biomarker trend" in high["key_drivers"])
check("risk tool: probabilities ordered", low["relapse_probability"] < mid["relapse_probability"] < high["relapse_probability"])
wrapped = relapse_risk_tool.predict_relapse_risk(72, 3, 3, "rising", 55)  # @tool returns a ToolResponse
check("risk tool: @tool wrapper returns same result", wrapped.content["risk_band"] == "HIGH")
for label, args in {
    "age 250": (250, 6, 1, "stable", 80),
    "negative age": (-5, 6, 1, "stable", 80),
    "adherence 150": (60, 6, 1, "stable", 150),
    "negative adherence": (60, 6, 1, "stable", -1),
    "negative months": (60, -3, 1, "stable", 80),
    "negative relapses": (60, 6, -1, "stable", 80),
    "bad trend": (60, 6, 1, "sideways", 80),
}.items():
    bad = relapse_risk_tool.score_relapse_risk(*args)
    check(f"risk tool: rejects {label}", "error" in bad and "risk_band" not in bad)
check("risk tool: boundary values accepted", "risk_band" in relapse_risk_tool.score_relapse_risk(0, 0, 0, "stable", 100)
      and "risk_band" in relapse_risk_tool.score_relapse_risk(120, 600, 20, "rising", 0))
check("risk tool: wrapper passes the error through",
      "error" in relapse_risk_tool.predict_relapse_risk(250, 6, 1, "stable", 80).content)


# Specs parse against the installed ADK
for f in sorted((LAB / "agents").glob("*.yaml")):
    try:
        Agent.model_validate(yaml.safe_load(f.read_text()))
        check(f"spec parses: agents/{f.name}", True)
    except Exception as e:  # noqa: BLE001
        print(e)
        check(f"spec parses: agents/{f.name}", False)

try:
    KnowledgeBase.model_validate(yaml.safe_load((LAB / "knowledge" / "clinical_kb.yaml").read_text()))
    check("spec parses: knowledge/clinical_kb.yaml", True)
except Exception as e:  # noqa: BLE001
    print(e)
    check("spec parses: knowledge/clinical_kb.yaml", False)

for doc in yaml.safe_load((LAB / "knowledge" / "clinical_kb.yaml").read_text())["documents"]:
    check(f"kb document exists: {doc}", (LAB / "knowledge" / doc).exists())

# Control files
for f in sorted((LAB / "controls").glob("*.yaml")):
    spec = yaml.safe_load(f.read_text())
    ctl = spec.get("control", {})
    check(f"control spec: controls/{f.name}",
          spec.get("spec_version") == "v1" and spec.get("kind") == "control"
          and ctl.get("artifact_name") and ctl.get("name") == f.stem
          and ctl.get("hooks") and ctl.get("agent_names") == ["clinical_assistant"])
name_guard = yaml.safe_load((LAB / "controls" / "name_guard.yaml").read_text())["control"]["config"]
check("name_guard: prompt has the [[content]] placeholder and names its block keyword",
      "[[content]]" in name_guard["prompt_template"] and name_guard["keywords_to_block"] in name_guard["prompt_template"])
for ctl_name in ("pii_mask", "clinic_id_mask"):
    patterns = yaml.safe_load((LAB / "controls" / f"{ctl_name}.yaml").read_text())["control"]["config"]["custom_patterns"]
    check(f"{ctl_name}: custom patterns are valid regular expressions", all(re.compile(x) for x in patterns))
file_no = re.compile(yaml.safe_load((LAB / "controls" / "clinic_id_mask.yaml").read_text())["control"]["config"]["custom_patterns"][0])
check("clinic_id_mask: matches a file number and not a clinical value",
      bool(file_no.search("patient file number FN-482913")) and not file_no.search("58 year old, SYN-CXR-0002, 0.74"))

# Optional extras, checked only if the lab/poc folder exists
HAVE_POC = (LAB / "poc").is_dir()
if HAVE_POC:
    from ibm_watsonx_orchestrate.agent_builder.agents import ExternalAgent  # noqa: E402
    from ibm_watsonx_orchestrate.agent_builder.models.types import VirtualModel  # noqa: E402

    # The validator is chosen by the file's `kind`.
    for f in sorted((LAB / "poc").glob("*.yaml")):
        spec = yaml.safe_load(f.read_text())
        validator = {"external": ExternalAgent, "native": Agent, "model": VirtualModel}.get(spec.get("kind"))
        try:
            if validator is None:
                raise ValueError(f"unknown kind: {spec.get('kind')}")
            validator.model_validate(spec)
            check(f"spec parses: poc/{f.name} ({spec['kind']})", True)
        except Exception as e:  # noqa: BLE001
            print(e)
            check(f"spec parses: poc/{f.name}", False)

    # The Bedrock agent must point at the model registered by bedrock_model.yaml (virtual-model/ prefix).
    bedrock_model = yaml.safe_load((LAB / "poc" / "bedrock_model.yaml").read_text())
    bedrock_agent = yaml.safe_load((LAB / "poc" / "clinical_assistant_bedrock.yaml").read_text())
    check("bedrock: agent llm == virtual-model/ + model name", bedrock_agent["llm"].split("#")[0].strip() == f"virtual-model/{bedrock_model['name']}")

# The agents must reference tools that exist in lab/tools.
tool_names = {
    relapse_risk_tool.predict_relapse_risk.__tool_spec__.name,
    imaging_model_tool.analyze_study_by_id.__tool_spec__.name,
    cohort_analysis_tool.analyze_cohort.__tool_spec__.name,
}
step4 = yaml.safe_load((LAB / "agents" / "clinical_assistant_step4.yaml").read_text())
check("step4 agent: uses the cohort tool", "analyze_cohort" in step4["tools"])
for f in sorted((LAB / "agents").glob("clinical_assistant_step*.yaml")):
    instr = yaml.safe_load(f.read_text())["instructions"]
    check(f"{f.name}: tells the agent to list only the tool's drivers and surface tool errors",
          "ONLY the key drivers the tool returned" in instr and "tool returns an error" in instr)
check("step4 agent: tools exist", set(step4["tools"]) <= tool_names)
if HAVE_POC:
    check("bedrock agent: tools exist", set(bedrock_agent["tools"]) <= tool_names)
lg_cfg = yaml.safe_load((LAB / "demo" / "langgraph_agent" / "agent.yaml").read_text())
check("step4 collaborator == langgraph agent name", step4["collaborators"] == [lg_cfg["name"]])
check("langgraph agent.yaml has framework + entrypoint", lg_cfg["framework"] == "langgraph" and lg_cfg["deployment"]["code_bundle"]["entrypoint"] == "main:create_graph")

# Imaging tool
s = imaging_model_tool.lookup_study("syn-cxr-0002")
check("imaging: study lookup is case-insensitive and flags", s["flag_for_review"] is True and s["study_id"] == "SYN-CXR-0002")
check("imaging: normal study not flagged", imaging_model_tool.lookup_study("SYN-CXR-0001")["flag_for_review"] is False)
check("imaging: unknown study gives error", "error" in imaging_model_tool.lookup_study("NOPE"))
check("imaging: @tool wrapper returns same result", imaging_model_tool.analyze_study_by_id("SYN-CT-0003").content["modality"] == "CT chest")

# Cohort analysis tool
for g in cohort_analysis_tool.GROUPINGS:
    res = cohort_analysis_tool.summarize_cohort(g)
    check(f"cohort: {g} counts add up", sum(x["patients"] for x in res["groups"]) == res["total_patients"] == 1000
          and sum(x["relapses"] for x in res["groups"]) == round(res["overall_relapse_rate_pct"] * 10))
    check(f"cohort: {g} has no tiny groups", not any("caution" in x for x in res["groups"]))
rate = lambda g, name: next(x for x in cohort_analysis_tool.summarize_cohort(g)["groups"] if x["group"] == name)["relapse_rate_pct"]  # noqa: E731
check("cohort: rising biomarker clearly higher than falling", rate("biomarker_trend", "rising") > rate("biomarker_trend", "falling") + 10)
check("cohort: poor adherence higher than good", rate("adherence_band", "POOR (<60)") > rate("adherence_band", "GOOD (80+)"))
check("cohort: 3+ relapses higher than none", rate("prior_relapses", "3 or more") > rate("prior_relapses", "0"))
check("cohort: deterministic", cohort_analysis_tool.summarize_cohort("age_band") == cohort_analysis_tool.summarize_cohort("age_band"))
check("cohort: unknown grouping gives error", "error" in cohort_analysis_tool.summarize_cohort("zip_code"))
check("cohort: output has no patient-level rows", "SYN-P" not in str(cohort_analysis_tool.summarize_cohort("age_band")))
check("cohort: @tool wrapper returns same result", cohort_analysis_tool.analyze_cohort("age_band").content["grouped_by"] == "age_band")

# Evaluation cases, checked only if the lab/eval folder exists
if (LAB / "eval" / "data").is_dir():
    import json  # noqa: E402

    for f in sorted((LAB / "eval" / "data").glob("*.json")):
        case = json.loads(f.read_text())
        calls = [g for g in case["goal_details"] if g["type"] == "tool_call"]
        check(f"eval case {f.name}: agent name and tool exist",
              case["agent"] == step4["name"] and all(c["tool_name"] in tool_names for c in calls))
        check(f"eval case {f.name}: goals match the tool calls",
              set(case["goals"]) == {c["name"] for c in calls})
        check(f"eval case {f.name}: has a starting sentence and a check",
              bool(case["starting_sentence"]) and any(g["type"] == "assert_llm" for g in case["goal_details"]))
    # The relapse case's expected arguments must be accepted by the tool and give HIGH.
    relapse_case = json.loads((LAB / "eval" / "data" / "relapse_high.json").read_text())
    exp = next(g for g in relapse_case["goal_details"] if g["type"] == "tool_call")["args"]
    check("eval case relapse_high: expected args score HIGH", relapse_risk_tool.score_relapse_risk(**exp)["risk_band"] == "HIGH")
    bad_case = json.loads((LAB / "eval" / "data" / "bad_input.json").read_text())
    bexp = next(g for g in bad_case["goal_details"] if g["type"] == "tool_call")["args"]
    check("eval case bad_input: expected args are rejected by the tool", "error" in relapse_risk_tool.score_relapse_risk(**bexp))

# LangGraph agent
# Needs the optional `langgraph` package, skipped without it
try:
    import langgraph  # noqa: F401
    HAVE_LANGGRAPH = True
except ImportError:
    HAVE_LANGGRAPH = False
    print("SKIP  langgraph tests (optional: pip install langgraph)")

if HAVE_LANGGRAPH:
    sys.path.insert(0, str(LAB / "demo" / "langgraph_agent"))
    import main as coach  # noqa: E402
    from langchain_core.messages import HumanMessage  # noqa: E402

    check("langgraph: extracts 55%", coach.extract_adherence("takes about 55% of doses") == 55.0)
    check("langgraph: extracts worded value", coach.extract_adherence("adherence is 72") == 72.0)
    check("langgraph: rejects 140%", coach.extract_adherence("adherence 140%") is None)
    check("langgraph: bands", [coach.assess(v)[0] for v in (95, 80, 79.9, 60, 59, 0)] == ["GOOD", "GOOD", "PARTIAL", "PARTIAL", "POOR", "POOR"])
    app = coach.create_graph().compile()
    out = app.invoke({"messages": [HumanMessage(content="adherence 55%")]})["messages"][-1].content
    check("langgraph: POOR plan + disclaimer", "POOR band" in out and "Synthetic workshop rules" in out)
    out = app.invoke({"messages": [HumanMessage(content="what should I do?")]})["messages"][-1].content
    check("langgraph: asks when no number", "percentage" in out)
    check("langgraph: create_agent alias", coach.create_agent is coach.create_graph)

# The fallback agent must match step4 except for the LangGraph collaborator.
nocollab = yaml.safe_load((LAB / "agents" / "clinical_assistant_step4_no_langgraph.yaml").read_text())
check("step4 fallback: same tools and knowledge base, no collaborators",
      nocollab["tools"] == step4["tools"] and nocollab["knowledge_base"] == step4["knowledge_base"]
      and not nocollab.get("collaborators"))

print()
print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
