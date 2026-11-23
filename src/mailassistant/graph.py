"""LangGraph wiring. Agents never call each other; they only read/write MailState."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .agents.action import ActionAgent
from .agents.critic import CriticAgent
from .agents.interpreter import InterpreterAgent
from .agents.retrieval import RetrievalAgent
from .agents.supervisor import SupervisorAgent
from .deps import Deps
from .state import MailState


def route_after_intake(state: MailState) -> str:
    return "respond" if state.get("needs_user_clarification") else "continue"


def route_after_critic(state: MailState) -> str:
    return state["verdict"]  # "verified" | "revise" | "escalate"; the revision cap is enforced by the Critic


def build_graph(deps: Deps, checkpointer=None):
    supervisor, retrieval = SupervisorAgent(deps), RetrievalAgent(deps)
    interpreter, critic, action = InterpreterAgent(deps), CriticAgent(deps), ActionAgent(deps)

    g = StateGraph(MailState)
    g.add_node("supervisor_intake", supervisor.intake)
    g.add_node("retrieval", retrieval.run)
    g.add_node("interpreter", interpreter.run)
    g.add_node("critic", critic.run)
    g.add_node("action_execute", action.execute_verified)
    g.add_node("action_escalate", action.escalate_to_caregiver)
    g.add_node("supervisor_respond", supervisor.respond)

    g.add_edge(START, "supervisor_intake")
    # Unreadable photo: short-circuit straight to the spoken "please retake" response.
    g.add_conditional_edges("supervisor_intake", route_after_intake,
                            {"continue": "retrieval", "respond": "supervisor_respond"})
    g.add_edge("retrieval", "interpreter")
    g.add_edge("interpreter", "critic")
    g.add_conditional_edges("critic", route_after_critic, {
        "verified": "action_execute",
        "revise": "interpreter",
        "escalate": "action_escalate",
    })
    g.add_edge("action_execute", "supervisor_respond")
    g.add_edge("action_escalate", "supervisor_respond")
    g.add_edge("supervisor_respond", END)
    return g.compile(checkpointer=checkpointer)
