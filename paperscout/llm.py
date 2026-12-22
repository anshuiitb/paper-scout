"""Language model calls. Each returns a validated Pydantic object."""

from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from . import config, prompts


class Plan(BaseModel):
    aspects: list[str] = Field(description="Self-contained questions that cover what was asked")
    queries: list[str] = Field(description="Keyword search queries")


class Review(BaseModel):
    review: str = Field(description="The review in markdown, with [n] citations")
    unanswered: list[str] = Field(description="Parts of the question the excerpts do not answer")
    notes: str = Field(description="Conflicts or limits in the evidence, or empty")


class Revision(BaseModel):
    review: str = Field(description="The whole corrected review in markdown")


def available() -> bool:
    return bool(config.GROQ_API_KEY)


def ask(model: str, prompt, schema: type[BaseModel], name: str, **values):
    """Fill the prompt, call Groq and return a `schema` object. `name` labels the call in LangSmith."""
    llm = ChatGroq(model=model, api_key=config.GROQ_API_KEY, temperature=0.2, max_retries=3, timeout=90)
    # Strict mode makes Groq follow the schema. The retry covers the rare reply that still does not parse.
    structured = llm.with_structured_output(schema, method="json_schema", strict=model.startswith("openai/gpt-oss"))
    chain = prompt | structured.with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)
    return chain.with_config(run_name=name).invoke(values)


def format_excerpts(evidence: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {e['paper']['title']} ({e['paper']['year']}), {e['heading']}\n{e['text']}"
                       for i, e in enumerate(evidence, 1))


def make_plan(question: str, version: str | None = None) -> Plan:
    return ask(config.PLAN_MODEL, prompts.plan_prompt(version), Plan, "plan", question=question)


def write_review(question: str, aspects: list[str], evidence: list[dict], version: str | None = None) -> Review:
    return ask(config.WRITE_MODEL, prompts.write_prompt(version), Review, "write", question=question,
               aspects="\n".join(f"- {a}" for a in aspects), excerpts=format_excerpts(evidence))


def revise_review(review: str, failed: list[dict], evidence: list[dict]) -> Revision:
    return ask(config.WRITE_MODEL, prompts.revise_prompt(), Revision, "revise", review=review,
               failed="\n".join(f"- {c['text']} ({c['reason']})" for c in failed), excerpts=format_excerpts(evidence))
