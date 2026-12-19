# KnowledgePilot AI | Agentic RAG

An intelligent, self-correcting knowledge assistant built using **LangChain, LangGraph, Groq, NVIDIA Embeddings, Pinecone and Tavily**.

KnowledgePilot AI goes beyond traditional Retrieval-Augmented Generation (RAG) by dynamically selecting information sources, evaluating retrieved documents, searching the web when required, validating generated responses and correcting answers before presenting them to the user.

---

## Project Overview

Traditional RAG systems follow a fixed retrieval and generation pipeline. However, retrieved documents may be irrelevant, outdated or insufficient to answer a user's question accurately.

KnowledgePilot AI addresses these limitations by implementing three advanced RAG approaches:

- **Corrective RAG (CRAG):** Evaluates retrieved documents and searches alternative sources when necessary.
- **Adaptive RAG:** Dynamically selects between a vector database and public web search based on the user's question.
- **Self-RAG-inspired Reflection:** Evaluates generated answers for factual grounding and usefulness, with feedback-driven regeneration.

The project demonstrates how to build a controlled, decision-making Agentic RAG system using LangGraph.

---

## Key Features

- PDF, TXT and website document ingestion
- Token-based document chunking
- Semantic search using vector embeddings
- Pinecone vector database integration
- Public and internal knowledge separation
- Intelligent source routing
- Document relevance grading
- Real-time web search using Tavily
- Structured LLM outputs using Pydantic
- Hallucination and grounding evaluation
- Answer relevance and usefulness evaluation
- Feedback-driven answer regeneration
- Source attribution and citation validation
- Controlled retry mechanisms
- Safe abstention when sufficient evidence is unavailable

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM integration and prompt chains |
| LangGraph | Agentic workflow orchestration |
| Groq | LLM inference platform |
| GPT-OSS-20B | Routing, reasoning, grading and generation |
| NVIDIA Nemotron | Text embeddings |
| Pinecone | Vector database |
| Tavily | Public web search |
| Unstructured | Document loading and processing |
| Pydantic | Structured output validation |
| Tiktoken | Token-based text splitting |
| Python-dotenv | Environment variable management |

---

## System Architecture

```mermaid
flowchart TD
    A[User Question] --> B{Adaptive Router}

    B -->|Knowledge Base| C[Pinecone Vector Store]
    B -->|Public Information| D[Tavily Web Search]

    C --> E{Document Relevance Grader}
    D --> E

    E -->|Relevant Evidence| F[Generate Answer]
    E -->|Insufficient Evidence - Search Allowed| D
    E -->|No Permitted Evidence| K[Insufficient Evidence]

    F --> G{Grounding Evaluation}

    G -->|Grounded| H{Answer Quality Evaluation}
    G -->|Ungrounded - Retry Allowed| F
    G -->|Retry Limit Reached| K

    H -->|Useful| J[Final Answer with Sources]
    H -->|Incomplete - Search Allowed| D
    H -->|Retry with Existing Evidence| F
    H -->|Retry Limit Reached| K
```

The workflow uses conditional edges, structured state management and bounded reflection loops to control execution.

---

## Project Implementation

The project is divided into three progressive stages.

### Part 1: Knowledge Base and Retrieval

Build the foundation of a RAG system by collecting, processing and storing information in a vector database.

**Workflow:**

```mermaid
flowchart LR
    A[PDF / TXT / Websites] --> B[Document Loading]
    B --> C[Text Chunking]
    C --> D[NVIDIA Embeddings]
    D --> E[Pinecone Vector Database]
    F[User Query] --> G[Semantic Search]
    E --> G
    G --> H[Relevant Documents]
```

**Concepts covered:**

- Document loading
- Text splitting
- Embedding generation
- Vector databases
- Metadata
- Semantic search
- Document retrieval

### Part 2: Corrective RAG

Traditional retrieval does not guarantee that the retrieved documents contain useful information.

Corrective RAG introduces a document evaluation mechanism that determines whether retrieved information is relevant to the user's question.

If relevant information is unavailable in the vector database, the system can search the public web, provided the question permits external search.

**Concepts covered:**

- Retrieval grading
- Conditional routing
- Web search fallback
- Context preparation
- Grounded answer generation
- Structured outputs

### Part 3: Agentic RAG with Adaptive Routing and Reflection

The final stage introduces intelligent source selection and answer evaluation.

The system decides where to retrieve information, evaluates generated answers, collects additional evidence when appropriate and regenerates responses using evaluator feedback.

**Concepts covered:**

- Adaptive RAG
- Self-RAG-inspired evaluation
- LLM-based routing
- Hallucination grading
- Answer quality grading
- Reflection loops
- Conditional edges
- State management
- Bounded execution

---

## Knowledge Base

KnowledgePilot AI uses two categories of information.

### Public Knowledge

Public technical articles covering:

- Data cleaning using Pandas
- Python string functions and methods
- Date handling in Pandas
- Data filtering in Pandas
- Loading data using Pandas

The public knowledge base can be supplemented with Tavily web search when necessary.

### Internal Knowledge

Local PDF and TXT documents covering:

- Student support policies
- Learning platform guidelines
- Technical troubleshooting
- Course catalog
- Project submission guidelines

Internal questions are restricted to vector database retrieval and are not sent to public web search.

**Note:** The internal documents contain fictional information created for educational and demonstration purposes. They do not represent actual ConsoleFlare policies.

---

## Project Structure

```text
KnowledgePilot_AI/
│
├── data/
│   ├── course_catalog.txt
│   ├── learning_platform_guide.pdf
│   ├── project_submission_guidelines.pdf
│   ├── student_support_policy.pdf
│   └── technical_troubleshooting.txt
│
├── graph/
│   ├── nodes/
│   │   ├── retrieve.py
│   │   ├── rag_nodes.py
│   │   └── reflection_nodes.py
│   │
│   ├── state.py
│   ├── rag_chains.py
│   ├── reflection_chains.py
│   ├── part2_graph.py
│   └── part3_graph.py
│
├── config.py
├── sources.py
├── ingestion.py
├── ingest_utils.py
├── retrieve_demo.py
├── run_part2.py
├── main.py
├── requirements.txt
├── requirements-lock.txt
├── requirements-original-lock.txt
├── VERIFICATION.md
├── .gitignore
└── README.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Aman-gaur-1/KnowledgePilot_AI.git
cd KnowledgePilot_AI
```

### 2. Create a Virtual Environment

Python 3.12 is recommended based on the previously tested development environment.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Additional system dependencies may be required for PDF document processing.

### 4. Configure API Keys

Create a `.env` file in the root directory of the project.

```env
GROQ_API_KEY=your_groq_api_key
NVIDIA_API_KEY=your_nvidia_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key
```

API keys can be obtained from:

- Groq: https://console.groq.com/keys
- NVIDIA: https://build.nvidia.com/
- Pinecone: https://app.pinecone.io/
- Tavily: https://app.tavily.com/

Never commit your `.env` file or API credentials to GitHub.

### 5. Configure Pinecone

Create a dense, bring-your-own-vectors index in Pinecone with the following configuration:

| Parameter | Value |
|---|---|
| Index Name | knowledgepilot-ai |
| Dimensions | 2048 |
| Metric | Cosine |
| Namespace | consoleflare-knowledge |

These are the project's default settings and can be configured using environment variables.

Ensure that the index is ready before running document ingestion.

---

## Running the Project

### Step 1: Document Ingestion

Preview document loading and chunking without writing to Pinecone:

```bash
python ingestion.py --source all
```

Generate embeddings and store the documents in Pinecone:

```bash
python ingestion.py --source all --write
```

To ingest only local documents:

```bash
python ingestion.py --source local --write
```

To ingest only public articles:

```bash
python ingestion.py --source blogs --write
```

### Step 2: Test Document Retrieval

```bash
python retrieve_demo.py "How do I remove duplicates in Pandas?" --scope public
```

This retrieves relevant documents from Pinecone without generating an LLM response.

### Step 3: Run Corrective RAG

```bash
python run_part2.py "What is Pandera used for?" --scope public
```

This executes document retrieval, relevance grading, conditional web search and candidate answer generation.

### Step 4: Run the Final Agentic RAG System

```bash
python main.py "How do I remove duplicates in Pandas?" --scope public
```

For internal knowledge:

```bash
python main.py "What is the final project submission deadline?" --scope internal
```

For current public information:

```bash
python main.py "What is the latest stable version of Python?" --scope public
```

To inspect detailed execution and evaluation logs:

```bash
python main.py "What is the latest stable version of Python?" --scope public --debug
```

---

## Example Use Cases

| User Question | Expected Agent Behavior |
|---|---|
| How do I remove duplicates in Pandas? | Retrieve information from Pinecone and evaluate the answer |
| What is Pandera used for? | Retrieve information or search the public web |
| What is the latest stable version of Python? | Search public sources and evaluate freshness |
| What is the project submission deadline? | Retrieve internal documents |
| What is the CEO's personal phone number? | Abstain if supporting evidence is unavailable |

Actual execution paths depend on retrieved information and LLM evaluation results.

---

## Traditional RAG vs Agentic RAG

| Capability | Traditional RAG | KnowledgePilot AI |
|---|---|---|
| Document retrieval | Yes | Yes |
| Answer generation | Yes | Yes |
| Intelligent source selection | Usually No | Yes |
| Document relevance evaluation | Optional | Yes |
| Web search fallback | Optional | Yes |
| Hallucination evaluation | Optional | Yes |
| Answer quality evaluation | Optional | Yes |
| Feedback-driven correction | Usually No | Yes |
| Conditional workflows | Usually No | Yes |
| Controlled retry mechanism | Optional | Yes |
| Safe abstention | Optional | Yes |

---

## Model Configuration

| Configuration | Default Value |
|---|---|
| LLM | openai/gpt-oss-20b |
| Embedding Model | nvidia/nemotron-3.5-embed-1b |
| Embedding Dimensions | 2048 |
| Chunk Size | 500 tokens (approximate) |
| Chunk Overlap | 50 tokens (approximate) |
| Retrieval Top K | 4 |
| Temperature | 0 |
| Maximum Generation Attempts | 3 |
| Maximum Web Search Invocations | 2 |
| Graph Recursion Limit | 30 |

---

## Reliability and Safety Mechanisms

KnowledgePilot AI implements several mechanisms to improve answer reliability:

- Retrieved documents are evaluated before generation.
- Generated answers are evaluated against their cited evidence.
- Answers are checked for relevance and completeness.
- Generated source IDs are validated programmatically.
- Internal questions cannot trigger public web search.
- Retry limits prevent infinite execution loops.
- Unsupported answers are rejected.
- Rejected drafts are not presented as final answers.
- Document ingestion requires explicit write permission.

These mechanisms reduce common RAG failure modes but do not guarantee factual accuracy or complete protection against hallucinations and prompt injection.

---

## Current Limitations

- The application currently operates through a command-line interface.
- Conversation history is not persistently maintained.
- Retrieval is based on dense semantic search.
- Query expansion is primarily rule-based.
- Public and internal scope selection is a demonstration mechanism, not production-grade authorization.
- Hosted AI providers process relevant questions and document content.
- The revised workflow requires further live integration testing.

See `VERIFICATION.md` for the available verification results and known compatibility limitations.

---

## Future Enhancements

- LLM-based query rewriting
- Hybrid search
- Document reranking
- Multi-query retrieval
- Conversational memory
- LangSmith tracing and evaluation
- Human-in-the-loop workflows
- Additional knowledge sources
- Streamlit-based user interface
- FastAPI backend
- User authentication and authorization
- Docker-based deployment

---

## Learning Objectives

This project is designed for developers, AI engineers and students who want to understand how production-oriented RAG workflows are designed.

By completing this project, learners will understand:

- How Retrieval-Augmented Generation works
- How documents are processed and stored in vector databases
- How LangChain integrates language models and external services
- How LangGraph manages stateful AI workflows
- How AI systems make conditional decisions
- How retrieval quality can be improved
- How generated answers can be evaluated and corrected
- How traditional RAG evolves into Agentic RAG

---

## Official Documentation

- LangChain: https://docs.langchain.com/
- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview
- Groq: https://console.groq.com/docs
- NVIDIA: https://build.nvidia.com/
- Pinecone: https://docs.pinecone.io/
- Tavily: https://docs.tavily.com/

---

## Developed By

**ConsoleFlare | Generative AI & Agentic AI**

This project is part of ConsoleFlare's practical AI engineering learning initiative, focused on building intelligent applications using real-world tools and architectures.

Website: https://consoleflare.com

---

If you find this project useful, consider giving the repository a star.

**Learn. Build. Experiment. Innovate.**
