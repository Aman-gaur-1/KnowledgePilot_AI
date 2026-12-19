from graph.state import GraphState
from ingestion import get_retriever


def retrieve(state: GraphState) -> GraphState:
    """Read the question and return a partial state update."""
    question = state["question"].strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    retriever = get_retriever(state.get("scope", "public"))
    documents = retriever.invoke(question)
    print(f"---RETRIEVE: {len(documents)} documents---")
    return {"documents": documents}
