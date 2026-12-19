"""Simple state and node functions; reuse the Part 1 retriever."""
from datetime import date
from typing import Literal, TypedDict
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from config import require_key
from graph.nodes.retrieve import retrieve
from graph.rag_chains import get_generation_chain, get_retrieval_grader


class CorrectiveState(TypedDict, total=False):
    question: str
    scope: Literal["public", "internal"]
    documents: list[Document]
    generation: str
    source_ids: list[int]
    search_failed: bool
    feedback: str  # Optional; used by Part 3 reflection.
    candidate_issue: str  # Why generation abstained or failed citation validation.
    status: Literal["candidate", "insufficient"]


def retrieve_documents(state: CorrectiveState) -> dict:
    if state.get("scope") not in {"public", "internal"}:
        raise ValueError("Choose public or internal scope explicitly.")
    return retrieve(state)


def grade_documents(state: CorrectiveState) -> dict:
    relevant = []
    documents = state.get("documents", [])
    if not documents:
        return {"documents": relevant}

    grader = get_retrieval_grader()
    for doc in documents:
        result = grader.invoke({
            "question": state["question"],
            "document": doc.page_content,
        })
        print(f"---GRADE: {result.binary_score.upper()}---")
        if result.binary_score == "yes":
            relevant.append(doc)
    return {"documents": relevant}


def web_search(state: CorrectiveState, *, query: str | None = None, domains: list[str] | None = None) -> dict:
    if state.get("scope") != "public":
        raise ValueError("External search is allowed only for public questions.")

    require_key("TAVILY_API_KEY")
    try:
        tool = TavilySearch(max_results=3)
        request = {"query": query or state["question"]}
        if domains:
            request["include_domains"] = domains
        response = tool.invoke(request)
        if not isinstance(response, dict):
            raise ValueError("Unexpected search response")
        results = response.get("results")
        if not isinstance(results, list):
            raise ValueError("Missing search results")
    except Exception as exc:
        print(f"---WEB SEARCH FAILED: {type(exc).__name__}---")
        return {"documents": [], "search_failed": True}

    documents = []
    for item in results[:3]:
        if not isinstance(item, dict):
            continue
        text = item.get("content")
        url = item.get("url")
        if not isinstance(text, str) or not text.strip():
            continue
        if not isinstance(url, str):
            continue
        try:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                continue
        except ValueError:
            continue
        if domains and not any(
            parsed.hostname == domain or parsed.hostname.endswith("." + domain)
            for domain in domains
        ):
            continue
        documents.append(Document(
            page_content=text.strip(),
            metadata={
                "source": url,
                "title": str(item.get("title") or url),
                "source_type": "web",
                "visibility": "public",
                "synthetic": False,
                "published_date": str(item.get("published_date") or "unknown"),
            },
        ))
    print(f"---WEB SEARCH: {len(documents)} usable results---")
    return {"documents": documents, "search_failed": False}


def format_context(documents: list[Document], source_ids: list[int] | None = None) -> str:
    blocks = []
    ids = source_ids if source_ids is not None else range(1, len(documents) + 1)
    for number, doc in zip(ids, documents):
        meta = doc.metadata
        blocks.append(
            f"[{number}] {meta.get('title', 'Untitled')}\n"
            f"Source: {meta.get('source', 'unknown')}\n"
            f"Published: {meta.get('published_date', 'unknown')}\n"
            f"Synthetic: {meta.get('synthetic', False)}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(blocks)


def insufficient_evidence(state: CorrectiveState) -> dict:
    return {
        "generation": "I do not have sufficient evidence to answer this question.",
        "source_ids": [],
        "status": "insufficient",
    }


def generate(state: CorrectiveState) -> dict:
    documents = state.get("documents", [])
    if not documents:
        return {**insufficient_evidence(state), "candidate_issue": "No evidence available."}

    result = get_generation_chain().invoke({
        "question": state["question"],
        "context": format_context(documents),
        "as_of": date.today().isoformat(),
        "feedback": state.get("feedback", ""),
    })
    answer = result.answer.strip()
    source_ids = []
    for number in result.source_ids:
        if not 1 <= number <= len(documents):
            return {**insufficient_evidence(state), "candidate_issue": "Source ID outside evidence list."}
        if number not in source_ids:
            source_ids.append(number)

    if not answer or not source_ids:
        return {**insufficient_evidence(state), "candidate_issue": "Empty answer or no supporting source IDs."}
    if any(doc.metadata.get("synthetic") for doc in documents):
        answer = "Synthetic demonstration data — not actual ConsoleFlare policy.\n\n" + answer
    return {
        "generation": answer,
        "source_ids": source_ids,
        "status": "candidate",
        "candidate_issue": "",
    }
