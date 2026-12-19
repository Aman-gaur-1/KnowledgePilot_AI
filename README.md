# KnowledgePilot AI — Student Edition v2

**ConsoleFlare | Agentic RAG from Scratch | Parts 1, 2 and 3**

A runnable Python teaching project. Build a searchable knowledge base from public blog URLs and fictional local PDF/TXT documents, correct poor retrieval with public web search, then add adaptive routing and self-correction. The final graph implements **Corrective RAG, Self-RAG-inspired evaluation and Adaptive-RAG-inspired routing**. It is a controlled LangGraph workflow, not a reproduction of the original research models or a general-purpose autonomous agent.

## 1. Start here (Windows / PyCharm)

Extract the ZIP to a new folder. Open `KnowledgePilot_AI_Student_Edition` as the project root. Keep the original project as a backup. The existing Part 1 source, retrieval node and five local source documents are included unchanged.

Use your working Part 1 Python environment if available. Select its interpreter in PyCharm (Settings > Project > Python Interpreter). Otherwise create a new virtual environment using a compatible Python version (the previous Part 1 work used Python 3.12; the original lock was captured from a later Python 3.14 environment). The previous Student Edition ran on the instructor’s Windows Python 3.12 environment. This revision needs to be retested there.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

The commands use the virtual environment executable directly, so activation is optional. `requirements-original-lock.txt` is a reference snapshot from the original project, not a newly validated cross-platform lock. Prefer your already working Part 1 environment; otherwise use `requirements.txt` and resolve any dependency errors before recording. Do not install an old lock blindly. PDF loading uses Unstructured fast parsing; extra system dependencies may be required. Tokenizer setup may download encoding data.

### Updating the already-tested Student Edition

Use the separate v2 update ZIP to copy the changed files over your existing project root after backing them up. Do not delete or replace `.venv`, `.env`, or your local `requirements-lock.txt`. No new packages or Pinecone ingestion are required for this revision. Run the tests and live checks below again. Windows Smart App Control compatibility with the unsigned `meteorjson` binary remains unresolved; this update does not modify Windows security.

## 2. Configure credentials

Fill `.env` with your own API keys (or copy your existing Part 1 `.env` locally). Do not paste credentials into chat, recordings, or GitHub.

| Variable | Provider |
| --- | --- |
| `GROQ_API_KEY` | https://console.groq.com/keys |
| `NVIDIA_API_KEY` | https://build.nvidia.com/ |
| `PINECONE_API_KEY` | https://app.pinecone.io/ |
| `TAVILY_API_KEY` | https://app.tavily.com/ |

The default model, vector dimension, index and namespace are identical to Part 1. Check the configured index name and namespace before writes. The local documents are **fictional training data**, not real ConsoleFlare policies. Hosted services receive the question and relevant text; do not use confidential or personal information.

## 3. Check providers and run Part 1

```powershell
.\.venv\Scripts\python.exe smoke_test.py all
```

This is a live API check, not an offline test. It may consume provider quotas. If Pinecone reports that the index does not exist, create a dense bring-your-own-vectors index manually with the expected embedding dimension (2048 by default) and cosine metric. The index must be Ready. No script creates or deletes indexes automatically.

**Already indexed during Part 1?** Reuse the same model, index and namespace. Do not re-ingest unless needed. For a fresh project, inspect the extracted content first:

```powershell
.\.venv\Scripts\python.exe ingestion.py --source local
.\.venv\Scripts\python.exe ingestion.py --source blogs
```

Those are dry runs. If both succeed, and you intend to write to the configured index, run:

```powershell
.\.venv\Scripts\python.exe ingestion.py --source all --write
```

The original code validates both embedding modes and the index configuration before upserts. Repeated unchanged chunks use stable IDs, but changed or removed content can leave stale records; use a new namespace for a new corpus version. If a public article fails to load or embed, inspect the specific error rather than bypassing safety filters. Historical chunk counts may differ from today's website contents. Wait for query visibility, then inspect retrieval:

```powershell
.\.venv\Scripts\python.exe retrieve_demo.py "How do I remove duplicates in Pandas?" --scope public
.\.venv\Scripts\python.exe retrieve_demo.py "What is the final project submission deadline?" --scope internal
```

## 4. Run Part 2 — Corrective RAG

```powershell
.\.venv\Scripts\python.exe run_part2.py "How do I remove duplicate rows in Pandas?" --scope public
.\.venv\Scripts\python.exe run_part2.py "What is the final project submission deadline?" --scope internal
.\.venv\Scripts\python.exe run_part2.py "What is Pandera used for?" --scope public
```

Part 2 retrieves, grades each result, conditionally searches the public web, grades web results and generates a candidate with valid source IDs. It does not evaluate the final answer for grounding or usefulness. Its status is `candidate` or `insufficient`.

## 5. Run Part 3 — the final agent

```powershell
.\.venv\Scripts\python.exe main.py "How do I remove duplicate rows in Pandas?" --scope public
.\.venv\Scripts\python.exe main.py "What is the final project submission deadline?" --scope internal
.\.venv\Scripts\python.exe main.py "What is the latest stable version of Python?" --scope public --debug
.\.venv\Scripts\python.exe main.py "What is the CEO's personal phone number?" --scope internal
```

| Question | Expected behavior (not a fixed live result) |
| --- | --- |
| Remove duplicates | Vector retrieval, relevance grading, candidate generation, evaluation |
| Submission deadline | Internal retrieval only; fictional answer if supported (14 calendar days after briefing, cohort-specific displayed deadline takes precedence) |
| Latest Python release | Prefer public web; must have current evidence or abstain |
| Unknown private information | Never use public search under internal scope; abstain if evidence is absent |

The router and graders are LLM decisions, so traces may differ between runs. The final answer is shown only when both evaluation checks pass. Rejected drafts are cleared before final output. Part 3 prints routing and evaluation reasons. The optional `--debug` flag prints candidate text and public search queries for local debugging; never use confidential data in these traces. Each invocation permits at most **3 generation attempts and 2 web-search node invocations**; provider-level retries can still cause multiple network requests. `recursion_limit=30` is a second graph-execution safeguard. If an unexpected provider exception occurs, the CLI exits with a sanitized error instead of claiming success.

### Final workflow

```mermaid
flowchart TD
    A[Question and explicit scope] --> B{Adaptive router}
    B -->|Vectorstore or internal| C[Retrieve]
    B -->|Public web| D[Web search]
    C --> E[Grade documents]
    D --> E
    E -->|Useful documents| F[Generate candidate]
    E -->|No useful documents and search allowed| D
    E -->|No permitted evidence| X[Insufficient evidence]
    F --> G{Evaluate grounding and usefulness}
    G -->|Both pass| Y[Accepted answer and sources]
    G -->|Incomplete or invalid and search allowed| D
    G -->|Retry with feedback and existing evidence| F
    G -->|No recovery allowed| X
```

The second public search expands the query; prior evidence is retained and merged with distinct results, then graded again. Explicit Python version/release questions restrict the public search to python.org. Both evaluation checks receive cited evidence. The two evaluation checks run within one graph node. Invalid candidates skip LLM evaluation and enter the same bounded recovery policy. The code is authoritative for exact branches.

## 6. Project structure

```text
KnowledgePilot_AI_Student_Edition/
├── .env.example
├── config.py                       # Part 1 unchanged
├── sources.py
├── ingestion.py
├── ingest_utils.py
├── retrieve_demo.py                # Run Part 1
├── run_part2.py                    # Run Part 2
├── main.py                         # Run final Part 3
├── smoke_test.py                   # Live provider checks
├── requirements.txt
├── data/                           # 5 fictional local files
├── graph/
│   ├── state.py                    # Part 1 unchanged
│   ├── rag_chains.py                # Grading + generation
│   ├── part2_graph.py               # Corrective RAG graph
│   ├── reflection_chains.py         # Router + two graders
│   ├── part3_graph.py               # Final graph
│   └── nodes/
│       ├── retrieve.py              # Part 1 unchanged
│       ├── rag_nodes.py              # Shared retrieval, grading, search, generation
│       └── reflection_nodes.py       # Feedback and bounded recovery
├── notes/                          # GitBook-ready Markdown
└── tests/test_workflows.py          # Optional instructor tests
```

The earlier complex final graph and superseded chain files are intentionally not bundled. Part 2's four-file implementation is retained, with small shared changes: cached chains and optional `feedback` passed to generation. Part 2 starts with no feedback; Part 3 supplies it on retries. `main.py` now runs the student final graph. `retrieve_demo.py` still runs the recorded retrieval checkpoint. The original ZIP remains untouched.

## 7. Optional no-key workflow checks

After installing dependencies, from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests use mocked provider outputs, so no API keys or network calls are needed to run them. They cover graph paths, failed search, citation validation, grounding recovery, internal search restrictions and bounded attempts. See `VERIFICATION.md` for what was actually checked here. These tests are not a substitute for live retrieval or evaluation accuracy checks.

## 8. Production limitations

The `public`/`internal` scope is a teaching switch, not authentication or authorization. Only public and synthetic data are appropriate for this prototype. LLM graders may make mistakes; valid source IDs and passing evaluations do not guarantee factual correctness. Prompt instructions reduce, but do not eliminate, prompt-injection risk. There is no automatic corpus cleanup, guaranteed real-time source verification, user authentication, observability backend or persistent conversation memory. These are deliberately outside this lesson.

Official documentation: [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [Groq integration](https://docs.langchain.com/oss/python/integrations/chat/groq), [Tavily integration](https://docs.langchain.com/oss/python/integrations/tools/tavily_search).
#   K n o w l e d g e P i l o t _ A I  
 