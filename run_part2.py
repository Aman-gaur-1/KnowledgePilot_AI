"""Run the Part 2 checkpoint independently of the final agent."""
import argparse

from graph.part2_graph import app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--scope", choices=["public", "internal"], required=True)
    args = parser.parse_args()
    question = args.question.strip()
    if not question:
        parser.error("Question cannot be empty.")

    try:
        result = app.invoke({"question": question, "scope": args.scope})
    except Exception as exc:
        print(f"Workflow failed: {type(exc).__name__}. Check configuration and provider access.")
        return 1

    print("\n--- ANSWER ---")
    print(result["generation"])
    print("\nStatus:", result["status"])
    if result.get("search_failed"):
        print("Public web search failed.")
    if result["source_ids"]:
        print("\n--- SOURCES ---")
        for number in result["source_ids"]:
            doc = result["documents"][number - 1]
            print(f"[{number}] {doc.metadata.get('title', 'Untitled')} | "
                  f"{doc.metadata.get('source', 'unknown')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
