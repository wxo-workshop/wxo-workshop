"""Adherence Coach: a small example LangGraph agent that can be imported into Orchestrate.

It has no LLM and calls no network service, so it needs no API keys. The rules are synthetic
and are not clinical guidance.
"""
import re
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

DISCLAIMER = "Synthetic workshop rules. Decision support only, not clinical guidance."

BANDS = (
    (80, "GOOD", ["Reinforce the current routine.", "Review again at the next scheduled visit."]),
    (60, "PARTIAL", ["Ask which doses are missed and why.", "Offer a pill organiser or phone reminders.", "Pharmacist adherence check at the next visit."]),
    (0, "POOR", ["Same-week call to explore barriers (cost, side effects, understanding).", "Simplify the regimen where clinically possible.", "Involve the pharmacist and, if the patient agrees, a family member."]),
)

_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_WORDED = re.compile(r"adherence\D{0,20}(\d{1,3}(?:\.\d+)?)", re.IGNORECASE)


class CoachState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    adherence: Optional[float]
    band: Optional[str]
    actions: Optional[list[str]]


def extract_adherence(text: str) -> Optional[float]:
    """Extract an adherence percentage from free text. Returns None if absent or out of range."""
    match = _PERCENT.search(text) or _WORDED.search(text)
    if not match:
        return None
    value = float(match.group(1))
    return value if 0 <= value <= 100 else None


def assess(adherence: float) -> tuple[str, list[str]]:
    """Map an adherence percentage to a band and a list of suggested actions."""
    for floor, band, actions in BANDS:
        if adherence >= floor:
            return band, list(actions)
    return BANDS[-1][1], list(BANDS[-1][2])


def parse_node(state: CoachState) -> dict:
    last = state["messages"][-1].content if state["messages"] else ""
    return {"adherence": extract_adherence(last if isinstance(last, str) else str(last))}


def route_after_parse(state: CoachState) -> str:
    return "assess" if state.get("adherence") is not None else "ask"


def ask_node(state: CoachState) -> dict:
    reply = (
        "I need the patient's medication adherence as a percentage (for example '62%') "
        "to suggest next steps. What is it?"
    )
    return {"messages": [AIMessage(content=reply)]}


def assess_node(state: CoachState) -> dict:
    band, actions = assess(state["adherence"])
    return {"band": band, "actions": actions}


def plan_node(state: CoachState) -> dict:
    lines = [f"Adherence {state['adherence']:g}% falls in the {state['band']} band. Suggested next steps:"]
    lines += [f"- {a}" for a in state["actions"]]
    lines.append(DISCLAIMER)
    return {"messages": [AIMessage(content="\n".join(lines))]}


def create_graph(config: RunnableConfig = None) -> StateGraph:
    """Factory referenced by agent.yaml (`main:create_graph`). Returns the uncompiled graph."""
    workflow = StateGraph(CoachState)
    workflow.add_node("parse", parse_node)
    workflow.add_node("ask", ask_node)
    workflow.add_node("assess", assess_node)
    workflow.add_node("plan", plan_node)
    workflow.add_edge(START, "parse")
    workflow.add_conditional_edges("parse", route_after_parse, {"assess": "assess", "ask": "ask"})
    workflow.add_edge("assess", "plan")
    workflow.add_edge("plan", END)
    workflow.add_edge("ask", END)
    return workflow


create_agent = create_graph


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    app = create_graph().compile()
    for text in ("Patient takes about 55% of doses", "What should I do?"):
        print(text, "->")
        print(app.invoke({"messages": [HumanMessage(content=text)]})["messages"][-1].content, "\n")
