"""Run the final Agentic RAG workflow (Part 3)."""
import argparse

from graph.part3_graph import app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--scope", choices=["public", "internal"], required=True)
    parser.add_argument("--debug", action="store_true", help="Show unverified candidate text locally.")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Question cannot be empty.")
    try:
        result = app.invoke({"question": args.question.strip(), "scope": args.scope, "debug": args.debug},
                            config={"recursion_limit": 30})
    except Exception as exc:
        print(f"Workflow failed: {type(exc).__name__}. Check configuration and provider access.")
        return 1

    print("\n--- FINAL ANSWER ---")
    print(result["generation"] if result.get("accepted") else
          "I do not have sufficient evidence to answer this question.")
    print("Status:", "accepted" if result.get("accepted") else "insufficient")
    print("Generation attempts:", result.get("generation_attempts", 0))
    print("Web searches:", result.get("web_search_attempts", 0))
    if not result.get("accepted"):
        print("Reason:", result.get("stop_reason", "No accepted answer."))
    if result.get("search_failed"):
        print("Public web search failed.")
    if result.get("accepted"):
        print("\n--- SOURCES ---")
        sources = {}
        for number in result["source_ids"]:
            doc = result["documents"][number - 1]
            source = doc.metadata.get("source", "unknown")
            entry = sources.setdefault(source, {"title": doc.metadata.get("title", "Untitled"), "ids": []})
            entry["ids"].append(str(number))
        for source, entry in sources.items():
            ids = ", ".join(entry["ids"])
            print(f"[{ids}] {entry['title']} | {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
