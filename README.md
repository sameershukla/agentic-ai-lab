# Agentic AI Lab

Companion code repository for the book  
**"From Tokens to Agents: Understanding, Building, and Scaling Modern AI Systems"**  
by Sameer Shukla

Every folder maps directly to a part of the book. Clone once, follow chapter by chapter.

---

## Who This Is For

- Developers moving from basic LLM API calls toward production-grade agentic systems
- Data engineers and architects entering the AI space
- Anyone reading the book who wants hands-on code alongside every concept

---

## Repository Structure

```
agentic-ai-lab/
│
├── llm-api-interaction/          # Part 4 — Talking to LLMs
│   ├── basic/                    #   System prompt + streaming call
│   ├── llm_tools/                #   Function calling & tool use
│   ├── memory/                   #   Short-term and long-term memory
│   └── prompt_template/          #   Reusable prompt skeleton
│
├── rag/                          # Part 2 — RAG fundamentals
│   ├── chunking/                 #   Why chunking matters; recursive splitter
│   ├── semantic-search/          #   Embeddings + FAISS from scratch
│   ├── vector/                   #   Vector DB with metadata filtering (Chroma)
│   ├── rag-pipeline/             #   Indexer → retriever → app
│   ├── hallucination/            #   Hallucination types + 3 detection levels
│   ├── langchain-basics/         #   LCEL, parsers, structured output, tools, memory
│   └── enterprise-rag-system/    #   End-to-end private-document RAG
│
├── advance-rag/                  # Part 3 — Advanced retrieval patterns
│   ├── agentic_rag/              #   Route → rewrite → retrieve → grade loop
│   ├── hybrid_search/            #   Semantic + keyword retrieval fused with RRF
│   ├── query_transformation/     #   Expansion, multi-query, HyDE
│   ├── ragas/                    #   RAG evaluation (hand-rolled + RAGAS)
│   └── reranking/                #   Bi-encoder retrieval + cross-encoder rerank
│
├── agentic_ai/                   # Part 5 — Agents & multi-agent systems
│   ├── 01_minimal_langgraph_chatbot.py
│   ├── 02_two_node_workflow.py
│   ├── 03_conditional_routing.py
│   ├── 04_tool_calling_react_agent.py
│   ├── 05_memory_with_message_history.py
│   ├── 06_human_approval_agent.py
│   ├── 07_supervisor_multi_agent.py
│   ├── 08_multi_tool_agent.py
│   └── 09_reflection_agent.py
│
└── tests/                        # Smoke tests for the no-API demos
```

---

## Learning Path

```
llm-api-interaction   →   Talk to the LLM cleanly: system prompts, streaming, tools, memory
        ↓
rag                   →   Ground LLMs in your own private, current data
        ↓
advance-rag           →   Make retrieval smarter with hybrid search, reranking, evaluation
        ↓
agentic_ai            →   Build agents that reason, plan, and act autonomously
```

---

## Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/sameershukla/agentic-ai-lab.git
cd agentic-ai-lab

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Add your API keys to .env
```

---

## Environment Variables

```bash
# .env  (every script calls load_dotenv(), so this file is all you need)
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Optional — override the models used by the examples
# CLAUDE_MODEL=claude-opus-5          # main calls
# CLAUDE_CHEAP_MODEL=claude-haiku-4-5 # judges & hallucination demos
```

Your API key is never written into any source file. It is always read from the environment.

---

## Module Overview

### `llm-api-interaction`
Direct Claude API calls — system prompts, streaming, function calling, and short/long-term memory.
*Book: Part 4*

| Sub-module | What it covers |
|---|---|
| `basic` | A single grounded, streamed call with a system prompt |
| `llm_tools` | Defining a tool, letting Claude call it, feeding the result back |
| `memory` | Message-list memory vs. extracted facts persisted across sessions (structured outputs) |
| `prompt_template` | A master prompt skeleton: role, task, context, examples, format |

### `rag`
Naive RAG from scratch — chunking strategies, FAISS indexing, retrieval, prompt augmentation, and hallucination detection.
*Book: Part 2*

| Sub-module | What it covers |
|---|---|
| `chunking` | Three chunking failure modes; `RecursiveCharacterTextSplitter` |
| `semantic-search` | Sentence-transformer embeddings + FAISS nearest-neighbour search |
| `vector` | Chroma with metadata filtering |
| `rag-pipeline` | Two-phase pipeline: `indexer.py` (once) → `app.py` (per query) |
| `hallucination` | Fabrication / intrinsic / extrinsic / partial, plus spot-check, score-threshold and LLM-as-judge detection |
| `langchain-basics` | LCEL chains, output parsers, structured output, tool calling, memory, minimal RAG |
| `enterprise-rag-system` | Private runbooks + logs + catalog → grounded answers with sources |

### `advance-rag`
Advanced retrieval engineering across five focused sub-modules:

| Sub-module | What it covers |
|---|---|
| `agentic_rag` | Retrieval agents that decide when and how to retrieve, rewrite on miss, and grade relevance |
| `hybrid_search` | Semantic + keyword retrieval combined with Reciprocal Rank Fusion |
| `query_transformation` | Query expansion, multi-query generation, and HyDE |
| `ragas` | Hand-rolled metric intuition, then a real RAGAS run (faithfulness, relevancy, precision, recall) |
| `reranking` | Bi-encoder retrieval followed by cross-encoder reranking |

*Book: Part 3*

### `agentic_ai`
A progressive, numbered sequence from a minimal LangGraph chatbot to a full reflection agent. Each file is self-contained and runnable independently.

| File | What it teaches |
|---|---|
| `01_minimal_langgraph_chatbot.py` | Minimal LangGraph state machine with a single LLM node |
| `02_two_node_workflow.py` | Two-node graph with explicit state transitions |
| `03_conditional_routing.py` | Conditional edges — routing decisions based on agent output |
| `04_tool_calling_react_agent.py` | ReAct agent with tool use and observe/act cycles |
| `05_memory_with_message_history.py` | Persistent memory across turns using message history |
| `06_human_approval_agent.py` | Human-in-the-loop: interrupt, review, and resume workflows |
| `07_supervisor_multi_agent.py` | Supervisor pattern — orchestrating multiple specialized subagents |
| `08_multi_tool_agent.py` | Agent with multiple tools and dynamic tool selection |
| `09_reflection_agent.py` | Self-critique and reflection loops for improved output quality |

*Book: Part 4 & 5*

## Tech Stack

| Component | Tool |
|---|---|
| LLM Client | Anthropic Claude (`anthropic` SDK, `langchain-anthropic`) |
| Agent Framework | LangGraph, LangChain |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`) |
| Vector Stores | FAISS, Chroma, LangChain `InMemoryVectorStore` |
| Hybrid Search | Semantic + keyword fused with RRF |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| RAG Evaluation | RAGAS |
| Language | Python 3.10+ |

---

## Running the Checks

```bash
ruff check .          # lint
pytest                # smoke-tests every demo that needs no API key
```

---

## About the Author

**Sameer Shukla** — Director of Data & AI Architecture

[LinkedIn](https://www.linkedin.com/in/sameershukla30/) · [GitHub](https://github.com/sameershukla) · [Book](https://www.freecodecamp.org/news/how-to-optimize-pyspark-jobs-handbook/)

---

## License

MIT — free to use, modify, and distribute with attribution.
