"""Language model calls. Each returns a validated Pydantic object."""

import hashlib
import hmac
import logging
import re
import secrets
from typing import Literal

from groq import BadRequestError
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from . import config, prompts
from .cache import Cache

log = logging.getLogger(__name__)
answers = Cache(400)


class NamedPaper(BaseModel):
    name: str = Field(description="The method, model or dataset exactly as the question writes it")
    title: str = Field(description="Exact title of the paper that introduced it, as you remember it. Give your best "
                                   "guess, because a wrong title is simply not found. Do not repeat the name alone")


class Plan(BaseModel):
    aspects: list[str] = Field(description="Self-contained questions that cover what was asked")
    queries: list[str] = Field(description="Keyword search queries")
    named: list[NamedPaper] = Field(description="Every specific method, model, dataset or paper the question names, with the "
                                                "title of its paper. Empty only if the question names none")
    known: list[str] = Field(description="Exact titles of up to 3 well-known papers whose main finding answers the question, "
                                         "the most likely first. Empty if you know none")


class Review(BaseModel):
    review: str = Field(description="The review in markdown, with [n] citations")
    unanswered: list[str] = Field(description="Parts of the question the excerpts do not answer")
    notes: str = Field(description="Conflicts or limits in the evidence, or empty")


class Rewrite(BaseModel):
    number: int = Field(description="The number of the sentence it replaces")
    sentence: str = Field(description="The corrected sentence with its citations, or empty to remove it")


class Revision(BaseModel):
    rewrites: list[Rewrite]


class Verdict(BaseModel):
    sentence: int = Field(description="The sentence's number")
    conditions: str = Field(description="At most 12 words: who or what was studied, and anything done first, such as a "
                                        "treatment, that the sentence leaves out")
    problem: str = Field(description="At most 20 words: what is wrong and what the passage says instead. Empty if supported")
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
    return bool(config.GROQ_API_KEY or config.GEMINI_API_KEY)


def is_gemini(model: str) -> bool:
    return model.startswith("gemini")


def chat(model: str, retries: int, settings: dict):
    if is_gemini(model):
        from langchain_google_genai import ChatGoogleGenerativeAI  # only loaded if it is needed, to save memory
        return ChatGoogleGenerativeAI(model=model, api_key=config.GEMINI_API_KEY, max_retries=retries,
                                      timeout=60, **settings)
    return ChatGroq(model=model, api_key=config.GROQ_API_KEY, temperature=0.2, max_retries=retries, timeout=90, **settings)


def ask(model: str, prompt, schema: type[BaseModel], name: str, retries: int = 3, settings: dict | None = None, **values):
    """Fill the prompt, call the model and return a `schema` object. `name` labels the call in LangSmith."""
    # Strict mode makes Groq follow the schema. The retry covers the rare reply that still does not.
    strict = {} if is_gemini(model) else {"strict": model.startswith("openai/gpt-oss")}
    structured = chat(model, retries, settings or {}).with_structured_output(schema, method="json_schema", **strict)
    chain = prompt | structured.with_retry(retry_if_exception_type=(OutputParserException, BadRequestError), stop_after_attempt=2)
    # The same prompt gets the same answer for a few hours, which saves the free quota when a question is repeated.
    return answers.get((model, schema.__name__, prompt.format(**values)), lambda: chain.with_config(run_name=name).invoke(values))


def ask_first(models: list[str], prompt, schema: type[BaseModel], name: str, settings=lambda model: {}, **values):
    """Ask the first model that is free, with Gemini last. Only the last one waits for its limit to reset, so a busy model
    costs no time."""
    models = [m for m in dict.fromkeys(models) if m] if config.GROQ_API_KEY else []
    if config.GEMINI_API_KEY:
        models.append(config.GEMINI_MODEL)
    for model in models[:-1]:
        try:
            return ask(model, prompt, schema, name, retries=0, settings=settings(model), **values)
        except Exception as error:
            log.warning("%s: %s is unavailable (%s), so the next model answers", name, model, type(error).__name__)
    return ask(models[-1], prompt, schema, name, settings=settings(models[-1]), **values)


def format_excerpts(evidence: list[dict], only: set[int] | None = None) -> str:
    """Numbered passages. `only` leaves some out but keeps the numbers of the rest."""
    return "\n\n".join(f"[{i}] {e['paper']['title']} ({e['paper']['year']}), {e['heading']}\n{e['text']}"
                       for i, e in enumerate(evidence, 1) if only is None or i in only)


TAG_KEY = secrets.token_bytes(32)


def fenced(text: str) -> str:
    """Mark text from outside with a secret tag. Its author cannot guess the tag, so the text cannot close it early."""
    tag = f"source-{hmac.new(TAG_KEY, text.encode(), hashlib.sha256).hexdigest()[:10]}"
    return f"<{tag}>\n{text}\n</{tag}>"


def make_plan(question: str, version: str | None = None) -> Plan:
    """Groq's free plan allows the planning model 100 requests a day, so the checking model stands in after that."""
    return ask_first([config.PLAN_MODEL, config.CHECK_MODEL], prompts.plan_prompt(version), Plan, "plan", question=question)


def write_review(question: str, aspects: list[str], evidence: list[dict], version: str | None = None) -> Review:
    return ask_first([config.WRITE_MODEL], prompts.write_prompt(version), Review, "write", question=question,
               aspects="\n".join(f"- {a}" for a in aspects), excerpts=fenced(format_excerpts(evidence)))


def revise_sentences(failed: list[dict], evidence: list[dict]) -> Revision:
    """Rewrite only the sentences that failed, using the excerpts they cite, or all of them if a citation is missing."""
    cited = {n for c in failed for n in c["ids"]} if all(c["ids"] for c in failed) else None
    listed = "\n".join(f"{i}. {c['text']} (Reason: {c['reason']})" for i, c in enumerate(failed, 1))
    return ask_first([config.WRITE_MODEL, config.PLAN_MODEL], prompts.revise_prompt(), Revision, "revise", failed=listed,
                     excerpts=fenced(format_excerpts(evidence, cited)))


def compare_settings(model: str) -> dict:
    """Groq counts max_tokens against the small limit on Qwen. The gpt-oss models need less thinking for this than usual."""
    if is_gemini(model):
        return {}
    return {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {"max_tokens": 950}


# Words that claim a reason or draw a conclusion. Models often add their own here.
REASONING = re.compile(r"\b(?:because|due to|owing to|thanks to|thereby|thus|therefore|hence|(?:which )?(?:suggest|indicat|show|"
                       r"demonstrat|highlight|reflect|imply)(?:s|ing|es)?(?: that)?|(?:which )?impli(?:es|ed))\b[^.;]*", re.I)


def with_reminder(sentence: str) -> str:
    """Point the checker at the part of a sentence that gives a reason, which it otherwise tends to skim over."""
    reason = REASONING.search(sentence)
    # At the start it is the main claim ("Results show ..."), not a reason added to one.
    return f'{sentence} (Reasoning to check: "{reason[0].strip()}")' if reason and reason.start() > 30 else sentence


def compare_with_sources(claims: list[dict], evidence: list[dict]) -> Verdicts:
    """Judge whether each sentence keeps the meaning of the passages it cites."""
    sentences = "\n".join(f"{i}. {with_reminder(c['text'])}" for i, c in enumerate(claims, 1))
    cited = {n for c in claims for n in c["ids"]}
    return ask_first([config.CHECK_MODEL, config.CHECK_BACKUP], prompts.check_prompt(), Verdicts, "compare",
                     compare_settings, sentences=sentences, excerpts=fenced(format_excerpts(evidence, cited)))


def classify_question(text: str) -> QuestionSafety:
    return ask_first([config.SAFETY_MODEL, config.PLAN_MODEL], prompts.question_safety_prompt(), QuestionSafety,
                     "screen question", text=fenced(text))


def find_instructions(passages: list[dict]) -> PassageSafety:
    """Uses the planning model, because Groq's free plan does not let the safety model read this much at once."""
    return ask_first([config.PLAN_MODEL], prompts.passage_safety_prompt(), PassageSafety, "screen passages",
               text=fenced(format_excerpts(passages)))
