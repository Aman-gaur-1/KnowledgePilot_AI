"""Final Agentic RAG: adaptive routing + corrective retrieval + reflection."""
from langgraph.graph import START, END, StateGraph

from graph.nodes.rag_nodes import retrieve_documents, grade_documents
from graph.nodes.reflection_nodes import (
    AgentState, MAX_GENERATION_ATTEMPTS, route_question, can_search, search_once,
    generate_candidate, evaluate_answer, stop_without_answer,
)


def choose_source(state: AgentState) -> str:
    if state["datasource"] == "websearch" and can_search(state):
        return "web_search"
    return "retrieve"


def after_grading(state: AgentState) -> str:
    if state.get("documents"):
        return "generate"
    if can_search(state):
        return "web_search"
    return "insufficient"


def after_evaluation(state: AgentState) -> str:
    if state.get("accepted") and state.get("evaluation") == "passed":
        return "accepted"
    if state.get("generation_attempts", 0) >= MAX_GENERATION_ATTEMPTS:
        return "insufficient"
    # More evidence may solve an incomplete answer; never search internal queries.
    if state.get("evaluation") in {"not_useful", "invalid_candidate"} and can_search(state):
        return "web_search"
    if state.get("documents"):
        return "generate"
    return "insufficient"


workflow = StateGraph(AgentState)
workflow.add_node("route", route_question)
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", search_once)
workflow.add_node("generate", generate_candidate)
workflow.add_node("evaluate", evaluate_answer)
workflow.add_node("insufficient", stop_without_answer)

workflow.add_edge(START, "route")
workflow.add_conditional_edges("route", choose_source, {
    "retrieve": "retrieve", "web_search": "web_search",
})
workflow.add_edge("retrieve", "grade_documents")
workflow.add_edge("web_search", "grade_documents")
workflow.add_conditional_edges("grade_documents", after_grading, {
    "generate": "generate", "web_search": "web_search", "insufficient": "insufficient",
})
workflow.add_edge("generate", "evaluate")
workflow.add_conditional_edges("evaluate", after_evaluation, {
    "accepted": END, "generate": "generate", "web_search": "web_search",
    "insufficient": "insufficient",
})
workflow.add_edge("insufficient", END)

app = workflow.compile()
