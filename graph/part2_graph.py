"""Corrective RAG: one retrieval pass and at most one web-search branch."""
from langgraph.graph import START, END, StateGraph

from graph.nodes.rag_nodes import (
    CorrectiveState, retrieve_documents, grade_documents,
    web_search, generate, insufficient_evidence,
)


def decide_after_grading(state: CorrectiveState) -> str:
    if state.get("documents"):
        return "generate"
    if state.get("scope") == "public":
        return "web_search"
    return "insufficient"


def decide_after_web_grading(state: CorrectiveState) -> str:
    if state.get("documents"):
        return "generate"
    return "insufficient"


workflow = StateGraph(CorrectiveState)
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("grade_web_results", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("insufficient", insufficient_evidence)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges("grade_documents", decide_after_grading, {
    "generate": "generate",
    "web_search": "web_search",
    "insufficient": "insufficient",
})
workflow.add_edge("web_search", "grade_web_results")
workflow.add_conditional_edges("grade_web_results", decide_after_web_grading, {
    "generate": "generate",
    "insufficient": "insufficient",
})
workflow.add_edge("generate", END)
workflow.add_edge("insufficient", END)
app = workflow.compile()
