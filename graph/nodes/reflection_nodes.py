"""Part 3 extends the Part 2 nodes rather than rebuilding them."""
from datetime import date
import re
from typing import Literal

from graph.nodes.rag_nodes import (
    CorrectiveState, format_context, generate, insufficient_evidence, web_search,
)
from graph.reflection_chains import get_router, get_grounding_grader, get_answer_grader

MAX_GENERATION_ATTEMPTS = 3
MAX_WEB_SEARCHES = 2


class AgentState(CorrectiveState, total=False):
    datasource: Literal["vectorstore", "websearch"]
    generation_attempts: int
    web_search_attempts: int
    evaluation: Literal["passed", "ungrounded", "not_useful", "invalid_candidate"]
    accepted: bool
    debug: bool
    stop_reason: str


def route_question(state: AgentState) -> dict:
    scope = state.get("scope")
    if scope not in {"public", "internal"}:
        raise ValueError("Choose public or internal scope explicitly.")
    if not state.get("question", "").strip():
        raise ValueError("Question cannot be empty.")

    if scope == "internal":
        datasource = "vectorstore"
        reason = "Internal scope permits vector retrieval only."
    else:
        result = get_router().invoke({"question": state["question"]})
        datasource = result.datasource
        reason = result.reason

    print(f"---ROUTE: {datasource.upper()}---")
    print("Route reason:", reason)
    # Fresh state for each invocation, including when a caller reuses a dict.
    return {
        "datasource": datasource, "generation_attempts": 0,
        "web_search_attempts": 0, "feedback": "", "accepted": False,
        "documents": [], "source_ids": [], "generation": "", "search_failed": False,
        "status": "insufficient", "evaluation": "invalid_candidate",
        "candidate_issue": "", "stop_reason": "",
    }


def can_search(state: AgentState) -> bool:
    return (state.get("scope") == "public"
            and state.get("web_search_attempts", 0) < MAX_WEB_SEARCHES)


def search_once(state: AgentState) -> dict:
    if not can_search(state):
        raise ValueError("Web search is not permitted or its budget is exhausted.")
    attempt = state.get("web_search_attempts", 0) + 1
    question = state["question"]
    query = question
    domains = None
    # A small, explicit example of preferring an authoritative source.
    if re.search(r"\b(?:version of python|release of python|python(?:'s)? "
                 r"(?:latest |current )?(?:stable )?(?:version|release))\b", question.lower()):
        domains = ["python.org"]
        query += " official Python downloads stable release"
    if attempt > 1:
        query += f" authoritative sources official documentation as of {date.today().isoformat()}"
    print(f"---WEB SEARCH ATTEMPT: {attempt}/{MAX_WEB_SEARCHES}---")
    if domains:
        print("Preferred source:", ", ".join(domains))
    if state.get("debug"):
        print("Search query:", query)
    update = web_search(state, query=query, domains=domains)
    if state.get("debug"):
        for doc in update["documents"]:
            print("Web result:", doc.metadata.get("title"), "|", doc.metadata.get("source"))
            print("Excerpt:", doc.page_content[:300])
    # Keep previously graded evidence and add new, distinct excerpts.
    documents = list(state.get("documents", []))
    for doc in update["documents"]:
        if not any(old.metadata.get("source") == doc.metadata.get("source")
                   and old.page_content == doc.page_content for old in documents):
            documents.append(doc)
    return {**update, "documents": documents[:10], "web_search_attempts": attempt,
            "source_ids": [], "generation": "", "accepted": False}


def generate_candidate(state: AgentState) -> dict:
    attempts = state.get("generation_attempts", 0)
    if attempts >= MAX_GENERATION_ATTEMPTS:
        raise ValueError("Generation budget exhausted.")
    print(f"---GENERATION ATTEMPT: {attempts + 1}/{MAX_GENERATION_ATTEMPTS}---")
    update = generate(state)
    if state.get("debug") and update["status"] == "candidate":
        print("Candidate (not yet accepted):", update["generation"])
        print("Selected source IDs:", update["source_ids"])
    return {**update, "generation_attempts": attempts + 1, "accepted": False}


def evaluate_answer(state: AgentState) -> dict:
    if state.get("status") != "candidate" or not state.get("source_ids"):
        reason = state.get("candidate_issue") or "No supported candidate returned."
        print("---CANDIDATE REJECTED:", reason)
        return {"evaluation": "invalid_candidate", "accepted": False,
                "feedback": reason + " Return a supported answer with valid source IDs, or abstain."}

    # Evaluate only sources selected by the generator, not unrelated retrieved text.
    documents = state.get("documents", [])
    ids = state["source_ids"]
    if not all(1 <= number <= len(documents) for number in ids):
        print("---CANDIDATE REJECTED: Invalid source IDs---")
        return {"evaluation": "invalid_candidate", "accepted": False,
                "feedback": "Use only source IDs present in the evidence."}
    cited = [documents[number - 1] for number in ids]
    today = date.today().isoformat()
    context = format_context(cited, ids)
    grounding = get_grounding_grader().invoke({
        "as_of": today, "context": context, "answer": state["generation"],
    })
    print(f"---GROUNDING: {'PASS' if grounding.passed else 'FAIL'}---")
    print("Grounding reason:", grounding.reason)
    if not grounding.passed:
        return {"evaluation": "ungrounded", "accepted": False,
                "feedback": "Grounding check: " + grounding.reason}

    usefulness = get_answer_grader().invoke({
        "as_of": today, "question": state["question"], "answer": state["generation"],
        "context": context,
    })
    print(f"---ANSWER QUALITY: {'PASS' if usefulness.passed else 'FAIL'}---")
    print("Answer quality reason:", usefulness.reason)
    if not usefulness.passed:
        return {"evaluation": "not_useful", "accepted": False,
                "feedback": "Answer check: " + usefulness.reason}

    return {"evaluation": "passed", "accepted": True, "feedback": ""}


def stop_without_answer(state: AgentState) -> dict:
    # Never expose a rejected draft as the final answer.
    if not state.get("documents"):
        reason = "No relevant evidence remained after grading."
    else:
        reason = "No candidate passed evaluation within the retry budget."
    return {**insufficient_evidence(state), "accepted": False, "stop_reason": reason}
