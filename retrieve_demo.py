"""Part 1 checkpoint: retrieval only; no LLM answer generation yet."""
import argparse

from graph.nodes.retrieve import retrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default="How to handle missing values in Pandas?")
    parser.add_argument("--scope", choices=["public", "internal"], default="public")
    args = parser.parse_args()
    state = {"question": args.question, "scope": args.scope}
    state.update(retrieve(state))
    if not state["documents"]:
        print("No documents returned.")
    for number, doc in enumerate(state["documents"], 1):
        print(f"\n--- Document {number} ---")
        print(doc.page_content)
        print("Metadata:", doc.metadata)


if __name__ == "__main__":
    main()
