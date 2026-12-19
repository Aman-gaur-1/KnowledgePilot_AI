# Verification — Student Edition v2

## Previous Student Edition: instructor's live results

The instructor reported the following on Windows with Python 3.12:

- 20/20 original workflow tests passed using installed LangGraph.
- Groq structured output, NVIDIA 2048-dimensional query/passage embeddings, Pinecone and Tavily smoke checks passed.
- 6 of 7 live scenarios fully met their expected outcome, including Part 2 retrieval/fallback/abstention and Part 3 vectorstore routing, self-correction and internal retrieval.
- The latest Python release question routed to Tavily and abstained after three attempts; the direct web routing and bounded termination worked, but no useful answer was produced. The original trace did not show candidate text or evaluator reasons, so the exact cause of rejection remains unknown.
- Windows Smart App Control blocked an unsigned meteorjson binary; the instructor's diagnostic workaround allowed imports, but permanent compatibility with security enabled remains unresolved. This code update does not change security settings.

## v2 changes

- Preserve recorded Part 1 code, data and configuration. Part 2 retains the same graph and one-search policy; shared helpers gain optional domain/query inputs, original source numbering, candidate diagnostics and a clarified version-answer prompt.
- Part 3 allows at most three generation attempts and two public search-node invocations. New evidence is merged with prior evidence and regraded; duplicate excerpts are skipped, candidate IDs reset, and evidence is capped at ten chunks. Failed refreshes retain prior evidence if available.
- Narrow official-domain filter for Python release/version questions; check actual returned hostnames. The second public search expands the original question, not model-generated feedback. No latest version is hardcoded. This improves evidence acquisition but does not guarantee freshness or an accepted answer.
- Both evaluators see the cited evidence, including its original IDs. Print routing and evaluation reasons and invalid-candidate explanations. Optional debug logs include rejected/unverified candidate text and public search excerpts; use only with public or synthetic training data.
- Final source display groups repeated URLs while preserving all selected IDs. Internal scope still prevents external web search; it is not authentication and hosted LLM/embedding providers still receive inputs.

## v2 checks performed here

- 26 workflow tests passed using a temporary minimal graph executor and provider/document doubles, with real Pydantic schema instances. The test executor is not shipped. Five Part 2 checks and 21 Part 3 checks cover the previous paths and six additional checks for official-domain filtering, refreshed query/evidence, invalid-candidate logs, original source numbering, failed refresh recovery and debug opt-in.
- All 19 Python files and 24 Python code blocks in the GitBook notes parsed successfully. Eight complete source excerpts exactly match the packaged Python files.
- The recorded Part 1 source and data files were unchanged relative to the previous Student Edition ZIP. No new package requirement or credential is included. The previous ZIP is unchanged.

## Still required on the instructor's machine

Dependency installation was attempted here but LangGraph is unavailable from the configured package index. Real LangGraph v2 compile/invoke and live provider runs were not verified here. Test doubles do not validate actual graph-library compatibility, response format changes, source credibility or model judgment.

Run `python -m pytest -q`, then repeat the previously failing Python-release query using `--debug`. Compare the claimed answer and actual cited official release page manually. Repeat the successful Pandas, Pandera and internal deadline scenarios. If the evidence cannot establish a current answer, abstention remains the correct behavior. Do not assume the new version has fixed the live answer until retested.
