# Agentic AI Lab

Companion code for the book
**"From Tokens to Agents: Understanding, Building, and Scaling Modern AI Systems"**
by Sameer Shukla (Apress).

The book takes you from how a single token is processed to secured, observable agents
in production. This repository holds the runnable side of that journey: small,
self-contained Python scripts, one concept per file, organised in the order the book
teaches them. Every "Full working example" link in the book points to a path in this
repository.

---

## What you will build

- **Semantic search from scratch**: embeddings, FAISS, similarity thresholds.
- **A two-phase RAG pipeline**: index once, then answer from your own documents, with a fallback when retrieval is weak.
- **Hallucination detection** at three levels: manual spot checks, retrieval-score monitoring, and an LLM judge.
- **Advanced retrieval**: hybrid search with RRF, cross-encoder re-ranking, query expansion, multi-query and HyDE, and RAGAS evaluation.
- **Raw Claude API skills**: system prompts, streaming, tool use, short- and long-term memory, structured outputs.
- **Agents**: the agent loop in plain Python, ReAct, LangGraph state machines, human approval, supervisors with specialist workers, reflection, and retrieval agents.

---

## Repository structure

```
agentic-ai-lab/
├── foundations/             Part 1: tokens, embeddings, attention (Ch 2, 3, 6)
├── rag/                     Part 2: RAG fundamentals (Ch 9-13), LangChain basics (Ch 24-25)
├── advance-rag/             Part 3: advanced retrieval (Ch 14-19)
├── llm-api-interaction/     Part 4: talking to the Claude API (Ch 20-23)
├── agentic_ai/              Part 5: agents (Ch 26-33)
├── production/              Part 6: cost and trajectory checks (Ch 36-38)
└── tests/                   Offline tests (no API key, no paid calls)
```

Each top-level folder has its own README with what to run, in what order, and what to expect:
[rag](rag/README.md) · [advance-rag](advance-rag/README.md) ·
[llm-api-interaction](llm-api-interaction/README.md) · [agentic_ai](agentic_ai/README.md) ·
[foundations](foundations/README.md) · [production](production/README.md)

---

## Chapter navigation

| Ch | Chapter | Key concept | Directory | Code |
|---|---|---|---|---|
| 1 | What Happens When You Type a Prompt | The end-to-end request path | Concepts only | n/a |
| 2 | Tokens | Tokenization and cost | `foundations/` | [01_count_tokens.py](foundations/01_count_tokens.py) |
| 3 | Embeddings | Meaning as vectors | `foundations/` | [02_embedding_similarity.py](foundations/02_embedding_similarity.py) |
| 4 | Context Window | Finite attention budget | Concepts only | n/a |
| 5 | Neural Networks | Layers, weights, training | Concepts only | n/a |
| 6 | Self-Attention | Q, K, V by hand | `foundations/` | [03_attention_numpy.py](foundations/03_attention_numpy.py) |
| 7 | The Transformer Architecture | Stacked attention blocks | Concepts only | n/a |
| 8 | Why LLMs Need External Knowledge | RAG vs fine-tuning | Concepts only | n/a |
| 9 | Semantic Search | Cosine similarity, thresholds | `rag/semantic-search/` | [01_semantic_search.py](rag/semantic-search/01_semantic_search.py) |
| 10 | Chunking Strategies | Chunk size, overlap, metadata | `rag/chunking/` | [01](rag/chunking/01_chunking_demo.py) · [02](rag/chunking/02_recursive_char_text_splitter_demo.py) · [03](rag/chunking/03_chunk_with_metadata.py) |
| 11 | Vector Databases | Metadata filtering | `rag/vector/` | [01_vector_db_demo.py](rag/vector/01_vector_db_demo.py) |
| 12 | The RAG Pipeline | Index phase vs query phase | `rag/rag-pipeline/`, `rag/enterprise-rag-system/` | [indexer.py](rag/rag-pipeline/indexer.py) → [app.py](rag/rag-pipeline/app.py) · [enterprise demo](rag/enterprise-rag-system/01_enterprise_rag_system_demo.py) |
| 13 | Hallucination and Grounding | Hallucination types, 3 detection levels | `rag/hallucination/` | [01–05](rag/hallucination/) · [l1](rag/hallucination/l1_manual_spot_check.py) · [l2](rag/hallucination/l2_spot_check.py) · [l3](rag/hallucination/l3_llm_as_judge.py) |
| 14 | Hybrid Search | Semantic + keyword with RRF | `advance-rag/hybrid_search/` | [01_hybrid_search.py](advance-rag/hybrid_search/01_hybrid_search.py) · [02_rrf_demo.py](advance-rag/hybrid_search/02_rrf_demo.py) |
| 15 | Re-Ranking | Bi-encoder then cross-encoder | `advance-rag/reranking/` | [01_reranking.py](advance-rag/reranking/01_reranking.py) |
| 16 | Query Transformation | Expansion, multi-query, HyDE | `advance-rag/query_transformation/` | [00](advance-rag/query_transformation/00_query_transformation_overview.py) · [01](advance-rag/query_transformation/01_query_expansion_demo.py) · [02](advance-rag/query_transformation/02_multi_query_demo.py) · [03](advance-rag/query_transformation/03_hyde_demo.py) |
| 17 | Contextual Retrieval | Chunk context before embedding | `advance-rag/contextual_retrieval/` | [01_contextual_retrieval.py](advance-rag/contextual_retrieval/01_contextual_retrieval.py) |
| 18 | RAG Evaluation | Faithfulness, relevancy, precision, recall | `advance-rag/ragas/` | [01_ragas_demo.py](advance-rag/ragas/01_ragas_demo.py) · [02_ragas_evaluation.py](advance-rag/ragas/02_ragas_evaluation.py) |
| 19 | Agentic RAG | Retrieval as a decision | `advance-rag/agentic_rag/` | [01](advance-rag/agentic_rag/01_agentic_tool_calling_rag.py) · [02](advance-rag/agentic_rag/02_query_rewriting_agent.py) · [03](advance-rag/agentic_rag/03_grade_relevance.py) · [04](advance-rag/agentic_rag/04_agentic_rag_full.py) |
| 20 | LLM API Interaction | System prompt, streaming | `llm-api-interaction/basic/` | [llm_interaction.py](llm-api-interaction/basic/llm_interaction.py) |
| 21 | Prompt Engineering | Role, task, context, examples, format | `llm-api-interaction/prompt_template/` | [sample_template.txt](llm-api-interaction/prompt_template/sample_template.txt) |
| 22 | Function Calling and Tool Use | The tool round trip | `llm-api-interaction/llm_tools/` | [llm_tool_demo.py](llm-api-interaction/llm_tools/llm_tool_demo.py) |
| 23 | Memory | Message history vs extracted facts | `llm-api-interaction/memory/` | [short_term_memory.py](llm-api-interaction/memory/short_term_memory.py) · [long_term_memory.py](llm-api-interaction/memory/long_term_memory.py) |
| 24 | LangChain | LCEL, parsers, structured output | `rag/langchain-basics/` | [basic/](rag/langchain-basics/basic/) · [intermediate/](rag/langchain-basics/intermediate/) · [07 memory](rag/langchain-basics/advanced/07_memory_basic_chat.py) |
| 25 | Building a RAG Pipeline in LangChain | Retriever + prompt + model chain | `rag/langchain-basics/advanced/` | [08_basic_rag_pipeline.py](rag/langchain-basics/advanced/08_basic_rag_pipeline.py) |
| 26 | What is an Agent | The agent loop, no framework | `agentic_ai/` | [00_minimal_agent.py](agentic_ai/00_minimal_agent.py) |
| 27 | The ReAct Pattern | Thought, action, observation | `agentic_ai/` | [react_agent.py](agentic_ai/react_agent.py) (as printed) · [04 (LangGraph)](agentic_ai/04_tool_calling_react_agent.py) |
| 28 | LangGraph | State, nodes, edges, checkpointer | `agentic_ai/` | [01](agentic_ai/01_minimal_langgraph_chatbot.py) · [02](agentic_ai/02_two_node_workflow.py) · [03](agentic_ai/03_conditional_routing.py) · [05](agentic_ai/05_memory_with_message_history.py) |
| 29 | Multi-Tool Agents | Tool selection | `agentic_ai/` | [08_multi_tool_agent.py](agentic_ai/08_multi_tool_agent.py) |
| 30 | Human-in-the-Loop | interrupt() and resume | `agentic_ai/` | [06_human_approval_agent.py](agentic_ai/06_human_approval_agent.py) |
| 31 | Multi-Agent Systems | Supervisor + specialist workers | `agentic_ai/` | [07_supervisor_multi_agent.py](agentic_ai/07_supervisor_multi_agent.py) |
| 32 | The Reflection Pattern | Generate, critique, revise | `agentic_ai/` | [09_reflection_agent.py](agentic_ai/09_reflection_agent.py) |
| 33 | RAG Agents | Route, rewrite, retrieve, grade | `advance-rag/agentic_rag/` | [04_agentic_rag_full.py](advance-rag/agentic_rag/04_agentic_rag_full.py) |
| 34 | Production Agent Patterns | Choosing a pattern | Snippets in the book | n/a |
| 35 | LLMOps | Versioning, CI, rollback | Snippets in the book | n/a |
| 36 | Observability | Traces, run_id, alerts | `production/` | [cost.py](production/cost.py) (cost metric); other snippets in the book |
| 37 | Evaluating Agents | Golden sets, LLM judges | `production/` | [trajectory.py](production/trajectory.py); other snippets in the book |
| 38 | Cost and Latency Optimization | Routing, caching, batching | `production/` | [cost.py](production/cost.py) (worked example); other snippets in the book |
| 39 | Agent Security | Injection defense, least privilege | Snippets in the book | n/a |

---

## Prerequisites

- **Python 3.10 or later** (tested on 3.12).
- **An Anthropic API key**, for the scripts that call Claude. Create one in the Claude Console.
  About a third of the scripts need no key at all (see "Running without an API key").
- **About 3 GB of disk space**: `sentence-transformers` installs PyTorch, and the first run of
  an embedding demo downloads its model from Hugging Face (tens to hundreds of MB, cached afterwards).

## Setup

```bash
# 1. Clone
git clone https://github.com/sameershukla/agentic-ai-lab.git
cd agentic-ai-lab

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies (5-10 minutes the first time)
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env               # then edit .env and paste your key
```

## Environment variables

Every script calls `load_dotenv()`, so `.env` is all you need:

```bash
ANTHROPIC_API_KEY=your-anthropic-key-here

# Optional: override the models (defaults shown)
# CLAUDE_MODEL=claude-sonnet-5-5      # main calls (the model used in the book)
# CLAUDE_CHEAP_MODEL=claude-haiku-5-5 # judges, graders, hallucination demos
```

Your key is never written into any source file. `.env` is git-ignored; never commit it.

### Models and cost

- The defaults match the book: `claude-sonnet-5-5` for main calls and `claude-haiku-5-5` for cheap checks.
- Any active model works. If a model is retired after publication, its calls return HTTP 404.
  Set `CLAUDE_MODEL` / `CLAUDE_CHEAP_MODEL` to a current model from Anthropic's model-deprecations page.
- None of the scripts pass `temperature`, `top_p` or `top_k`. Current Claude models reject them.
- Most scripts make 1–5 API calls. The larger ones:
  - `advance-rag/agentic_rag/04_agentic_rag_full.py`: about 20 calls.
  - `agentic_ai/07_supervisor_multi_agent.py`: up to 25 graph steps.
  - `advance-rag/ragas/02_ragas_evaluation.py`: about 25–55 judge calls (more when judge output needs retries).

## Running the examples

Run every script from the repository root:

```bash
python rag/semantic-search/01_semantic_search.py
python agentic_ai/00_minimal_agent.py
```

- **The RAG pipeline has two phases.** Run `python rag/rag-pipeline/indexer.py` once, then `python rag/rag-pipeline/app.py`.
- **Two scripts are interactive:**
  - `agentic_ai/06_human_approval_agent.py` asks you to approve a booking (type `y` or `n`).
  - `rag/langchain-basics/advanced/07_memory_basic_chat.py` is a chat loop (type `exit` to quit).

### Running without an API key

These run fully offline:
- `rag/chunking/*`
- `rag/semantic-search/*`
- `rag/vector/*`
- `rag/rag-pipeline/indexer.py`
- `rag/hallucination/l2_spot_check.py`
- `advance-rag/hybrid_search/*`
- `advance-rag/reranking/*`
- `advance-rag/query_transformation/00_*` and `01_*`
- `advance-rag/ragas/01_ragas_demo.py`
- `agentic_ai/01`–`03`

## Tests

```bash
ruff check .     # lint
pytest           # offline: no API key, no network, no paid calls
```

The tests do three things:
- run every no-key demo;
- byte-compile every file;
- check agent control flow with fake clients: loops stop on every `stop_reason`, step caps hold, and multi-agent requests never end on an assistant turn.

**Tested versions (2026-12-19), Python 3.12:**

| Environment | anthropic | langchain-core | langchain-anthropic | langgraph | ragas |
|---|---|---|---|---|---|
| Fresh `pip install -r requirements.txt` | 2.23.0 | 1.9.5 | 1.9.1 | 1.3.5 | 0.4.4 |
| Older environment | 1.5.0 | 1.6.3 | 1.7.2 | 1.2.11 | n/a |

Every Claude-calling script was executed end to end against an offline mock of the Messages API.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `AuthenticationError` / `Could not resolve authentication method` | `ANTHROPIC_API_KEY` is missing from `.env`, or `.env` is not in the directory you run from |
| `404 not_found_error` for a model | The model is retired: set `CLAUDE_MODEL` / `CLAUDE_CHEAP_MODEL` to an active model |
| `400 ... temperature` | Remove `temperature` / `top_p` / `top_k` from your own code |
| `400` error about prefilling, or about the final assistant message | Your request ends with an assistant message. Current models need the conversation to end on a user turn (see `agentic_ai/07`) |
| `Index not found ... Run Phase A first` | `python rag/rag-pipeline/indexer.py`, then rerun `app.py` |
| `ModuleNotFoundError: langchain_huggingface` | `pip install -r requirements.txt` in the active venv |
| `ModuleNotFoundError: langchain.text_splitter` / `langchain.memory` | LangChain 1.x moved them: use `langchain_text_splitters`, or `RunnableWithMessageHistory` for memory |
| First embedding demo is slow or fails offline | It is downloading a model from Hugging Face; later runs use the cache |
| `429 rate_limit_error` | Wait and rerun; RAGAS is the most call-heavy script |

**Optional packages for two book-only snippets** (not needed by any script here):
`pip install langchain-experimental` (Chapter 10 SemanticChunker) and
`pip install langchain-classic` (Chapter 25 ConversationalRetrievalChain).

---

## About the author

**Sameer Shukla**, Director of Data & AI Architecture.
[LinkedIn](https://www.linkedin.com/in/sameershukla30/) · [GitHub](https://github.com/sameershukla) ·
[PySpark optimization handbook (freeCodeCamp)](https://www.freecodecamp.org/news/how-to-optimize-pyspark-jobs-handbook/)

## License

MIT: free to use, modify, and distribute with attribution.
