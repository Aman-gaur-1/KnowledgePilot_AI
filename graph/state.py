from typing import TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    question: str
    documents: list[Document]
    generation: str
    web_search: bool
    scope: str
    search_failed: bool
    insufficient_evidence: bool
    generation_attempts: int
    web_search_attempts: int
    evaluation: str
    feedback: str
    grounded: bool
    useful: bool
