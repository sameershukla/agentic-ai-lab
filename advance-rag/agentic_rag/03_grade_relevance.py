import os
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

class RelevanceGrade(BaseModel):
    grade: Literal["relevant", "not_relevant"]
    reasoning: str

# method="json_schema" = Claude's native structured outputs: the reply always
# matches RelevanceGrade, even on models that can't be forced to call a tool.
grader_llm = ChatAnthropic(model=MODEL).with_structured_output(RelevanceGrade, method="json_schema")

def grade_relevance(question: str, retrieved_doc: str) -> RelevanceGrade:
    return grader_llm.invoke([
        SystemMessage(content="""Grade whether the retrieved document
    helps answer the question. Be strict.
    relevant = document directly addresses the question.
    not_relevant = document does not help."""),
        HumanMessage(content=f"Question: {question}\n\nDocument: {retrieved_doc}")
    ])

#Test it
question = "How do I fix a Glue OOM error?"
docs = [
    "AWS Glue OOM errors are caused by insufficient DPU. Fix: increase DPU from 4 to 8.",  # relevant
    "Snowflake connection failures are usually caused by expired credentials.",               # not relevant
]

for doc in docs:
    grade = grade_relevance(question, doc)
    print(f"Grade:{grade.grade}")
    print(f"Reason:{grade.reasoning}")
