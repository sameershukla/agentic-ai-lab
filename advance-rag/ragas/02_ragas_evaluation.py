"""
RAG evaluation with RAGAS (Chapter 18).

Runs a tiny RAG pipeline over three questions, then scores it with the four
RAGAS metrics: faithfulness, answer relevancy, context precision, context recall.

Run: python advance-rag/ragas/02_ragas_evaluation.py   (needs ANTHROPIC_API_KEY)
"""

import os

from datasets import Dataset
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional model overrides) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")                 # answers questions
CHEAP_MODEL = os.getenv("CLAUDE_CHEAP_MODEL", "claude-haiku-5-5")  # judges them (Chapter 18)

# Step 1: Create the knowledge base
knowledge_base = [
    Document(
        page_content=(
            "RAG stands for Retrieval-Augmented Generation. "
            "It retrieves relevant documents and passes them to an LLM to generate grounded answers."
        )
    ),
    Document(
        page_content=(
            "Chunking splits large documents into smaller pieces so embeddings and retrieval work better."
        )
    ),
    Document(
        page_content=(
            "Embeddings convert text into vectors. Similar meanings usually have nearby vectors."
        )
    ),
    Document(
        page_content=(
            "RAGAS evaluates RAG pipelines using metrics such as faithfulness, "
            "answer relevancy, context precision, and context recall."
        )
    ),
]

# Step 2: Create embeddings and vector store
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(knowledge_base, embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Step 3: LLM that answers the questions
llm = ChatAnthropic(model=MODEL)

def rag_answer(question: str):
    retrieved_docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    prompt = f"""
    You are a helpful RAG assistant.
    Answer the question using only the context below.
    If the answer is not present in the context, say "I don't know."
    Context: {context}
    Question: {question}
    """
    response = llm.invoke(prompt)
    return {
        "question": question,
        "answer": response.text,
        "contexts": [doc.page_content for doc in retrieved_docs],
    }

# Step 4: Run the RAG pipeline
questions = [
    "What is RAG?",
    "Why is chunking important?",
    "What does RAGAS evaluate?",
]
rag_outputs = []

for question in questions:
    output = rag_answer(question)
    rag_outputs.append(output)
    print("\nQuestion:", output["question"])
    print("Answer:", output["answer"])
    print("Contexts:", output["contexts"])

# Step 5: Add ground truths
ground_truths = [
    "RAG retrieves relevant documents and gives them to an LLM so it can generate grounded answers.",
    "Chunking breaks large documents into smaller pieces, improving embeddings and retrieval.",
    "RAGAS evaluates RAG pipelines using faithfulness, answer relevancy, context precision, and context recall.",
]

eval_data = {
    "question": [item["question"] for item in rag_outputs],
    "answer": [item["answer"] for item in rag_outputs],
    "contexts": [item["contexts"] for item in rag_outputs],
    "ground_truth": ground_truths,
}

dataset = Dataset.from_dict(eval_data)

# Step 6: Evaluate using RAGAS
class JudgeChatAnthropic(ChatAnthropic):
    """
    RAGAS sets `llm.temperature` before every judge call. Claude 4.7 and later
    models reject non-default temperatures (and API version 2026-10-21 rejects
    the parameter on every model), so the judge ignores that assignment and
    always samples with the API default.
    """

    def __setattr__(self, name, value):
        if name == "temperature":
            return
        super().__setattr__(name, value)


def claude_finished(result) -> bool:
    """
    RAGAS checks that each judge reply finished, but it only recognises
    OpenAI-style finish reasons ("stop"). Claude reports "end_turn", which RAGAS
    would treat as truncated. Only a reply cut off by max_tokens is unfinished.
    """
    for generations in result.generations:
        for g in generations:
            message = getattr(g, "message", None)
            if message is not None and message.response_metadata.get("stop_reason") == "max_tokens":
                return False
    return True


# LangchainLLMWrapper and LangchainEmbeddingsWrapper are required:
# without them RAGAS ignores your LLM and silently falls back to OpenAI.
# The judge is a Haiku-sized model, as Chapter 18 recommends.
judge_llm = LangchainLLMWrapper(JudgeChatAnthropic(model=CHEAP_MODEL), is_finished_parser=claude_finished)
judge_embeddings = LangchainEmbeddingsWrapper(embedding_model)

result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=judge_llm,
    embeddings=judge_embeddings,
    raise_exceptions=True,  # surface judge errors instead of silently reporting NaN scores
)

print("\nRAGAS Evaluation Result:")
print(result)
