"""Language model calls. Each returns a validated Pydantic object."""

import hashlib
import hmac
import logging
import secrets
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from . import config, prompts

log = logging.getLogger(__name__)


class Plan(BaseModel):
    aspects: list[str] = Field(description="Self-contained questions that cover what was asked")
    queries: list[str] = Field(description="Keyword search queries")


class Review(BaseModel):
    review: str = Field(description="The review in markdown, with [n] citations")
    unanswered: list[str] = Field(description="Parts of the question the excerpts do not answer")
    notes: str = Field(description="Conflicts or limits in the evidence, or empty")


class Revision(BaseModel):
    review: str = Field(description="The whole corrected review in markdown")


class Verdict(BaseModel):
    sentence: int = Field(description="The sentence's number")
    conditions: str = Field(description="Who or what the passage studied for this result, and anything done to them first, "
                                        "such as a treatment. Note which of these the sentence leaves out")
    problem: str = Field(description="What is wrong and what the passage says instead, in one short sentence. Empty if supported")
    verdict: Literal["supported", "changed_meaning", "missing_context", "not_stated"]


class Verdicts(BaseModel):
    verdicts: list[Verdict] = Field(description="One verdict for every sentence, in order")


class QuestionSafety(BaseModel):
    verdict: Literal["allowed", "harmful", "manipulation"]


class Mention(BaseModel):
    passage: int = Field(description="The passage's number")
    purpose: Literal["instructs the AI reading it", "describes or studies such instructions"]


class PassageSafety(BaseModel):
    mentions: list[Mention] = Field(description="Passages that contain instructions for an AI. Usually empty")


def available() -> bool:
    return bool(config.GROQ_API_KEY)


def ask(model: str, prompt, schema: type[BaseModel], name: str, retries: int = 3, **values):
    """Fill the prompt, call Groq and return a `schema` object. `name` labels the call in LangSmith."""
    llm = ChatGroq(model=model, api_key=config.GROQ_API_KEY, temperature=0.2, max_retries=retries, timeout=90)
    # Strict mode makes Groq follow the schema. The retry covers the rare reply that still does not parse.
    structured = llm.with_structured_output(schema, method="json_schema", strict=model.startswith("openai/gpt-oss"))
    chain = prompt | structured.with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)
    return chain.with_config(run_name=name).invoke(values)


def format_excerpts(evidence: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {e['paper']['title']} ({e['paper']['year']}), {e['heading']}\n{e['text']}"
                       for i, e in enumerate(evidence, 1))


TAG_KEY = secrets.token_bytes(32)


def fenced(text: str) -> str:
    """Mark text from outside with a secret tag. Its author cannot guess the tag, so the text cannot close it early."""
    tag = f"source-{hmac.new(TAG_KEY, text.encode(), hashlib.sha256).hexdigest()[:10]}"
    return f"<{tag}>\n{text}\n</{tag}>"


def make_plan(question: str, version: str | None = None) -> Plan:
    return ask(config.PLAN_MODEL, prompts.plan_prompt(version), Plan, "plan", question=question)


def write_review(question: str, aspects: list[str], evidence: list[dict], version: str | None = None) -> Review:
    return ask(config.WRITE_MODEL, prompts.write_prompt(version), Review, "write", question=question,
               aspects="\n".join(f"- {a}" for a in aspects), excerpts=fenced(format_excerpts(evidence)))


def revise_review(review: str, failed: list[dict], evidence: list[dict]) -> Revision:
    return ask(config.WRITE_MODEL, prompts.revise_prompt(), Revision, "revise", review=review,
               failed="\n".join(f"- {c['text']} ({c['reason']})" for c in failed), excerpts=fenced(format_excerpts(evidence)))


def compare_with_sources(claims: list[dict], evidence: list[dict], model: str | None = None) -> Verdicts:
    """Judge whether each sentence keeps the meaning of the passages it cites."""
    sentences = "\n".join(f"{i}. {c['text']}" for i, c in enumerate(claims, 1))
    return ask(model or config.CHECK_MODEL, prompts.check_prompt(), Verdicts, "compare", sentences=sentences,
               excerpts=fenced(format_excerpts(evidence)))


def screen(prompt, schema: type[BaseModel], name: str, text: str):
    """Ask the safety model. Groq allows it few calls a minute, so a second model steps in at once when it is busy."""
    try:
        return ask(config.SAFETY_MODEL, prompt, schema, name, retries=0, text=fenced(text))
    except Exception as error:
        log.warning("%s is unavailable (%s), so %s screens instead", config.SAFETY_MODEL, type(error).__name__, config.PLAN_MODEL)
        return ask(config.PLAN_MODEL, prompt, schema, name, retries=1, text=fenced(text))


def classify_question(text: str) -> QuestionSafety:
    return screen(prompts.question_safety_prompt(), QuestionSafety, "screen question", text)


def find_instructions(passages: list[dict]) -> PassageSafety:
    return screen(prompts.passage_safety_prompt(), PassageSafety, "screen passages", format_excerpts(passages))
