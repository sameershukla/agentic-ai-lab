"""
09_reflection_agent.py: generate -> critique -> revise, in a loop (Chapter 32).

The loop stops when the critic replies with exactly APPROVED, or after
MAX_ITERATIONS revisions. Both exits matter: without APPROVED the critic always
finds something to "improve", and without the cap the answer drifts into
over-hedged caveats (the over-reflection failure mode).

Run:  python agentic_ai/09_reflection_agent.py   (needs ANTHROPIC_API_KEY in .env)
"""
import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

llm = ChatAnthropic(model=MODEL)
MAX_ITERATIONS = 2  # one or two revisions capture most of the gain (Chapter 32)

def generate_draft(question: str) -> str:
    prompt = f"""
     You are a helpful technical assistant.
     Write a short answer to this question:
     Question: {question} """.strip()
    response = llm.invoke(prompt)
    return response.text.strip()

def critique_draft(question: str, draft: str) -> str:
    prompt = f"""
    You are a strict reviewer.
    Review the draft answer below.
    Question: {question}
    Draft answer: {draft}

    Your job:
    - identify what is weak, vague, or missing
    - suggest how to improve it
    - be concise

    If the draft has no significant issues, respond with exactly: APPROVED
    """.strip()
    response = llm.invoke(prompt)
    return response.text.strip()

def is_approved(critique: str) -> bool:
    # Compare the whole reply, not a substring: "NOT APPROVED" must not count.
    return critique.strip().rstrip(".").upper() == "APPROVED"


def revise_draft(question: str, draft: str, critique: str) -> str:
    prompt = f"""
    You are improving an answer using reviewer feedback.

    Question:
    {question}
    
    Original draft:
    {draft}
    
    Reviewer feedback:
    {critique}
    
    Write a better final answer.
    Make it:
    - clearer
    - more specific
    - more useful
    """.strip()
    response = llm.invoke(prompt)
    return response.text.strip()


if __name__ == "__main__":
    question = "Why did my AWS Glue job fail?"

    print("=" * 60)
    print("USER QUESTION:")
    print(question)

    draft = generate_draft(question)
    print("\nDRAFT 1:")
    print(draft)

    approved = False
    for iteration in range(1, MAX_ITERATIONS + 1):
        critique = critique_draft(question, draft)
        print(f"\nCRITIQUE {iteration}:")
        print(critique)
        if is_approved(critique):
            approved = True
            print("\nCritic approved the draft: stopping early.")
            break
        draft = revise_draft(question, draft, critique)
        print(f"\nDRAFT {iteration + 1}:")
        print(draft)

    if not approved:
        print(f"\nReached MAX_ITERATIONS ({MAX_ITERATIONS}): stopping to avoid over-reflection.")

    print("\nFINAL ANSWER:")
    print(draft)
