"""Providers propose evidence. The service alone is allowed to publish it."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from labelqa.config import Settings
from labelqa.embedding import terms
from labelqa.store import Hit

REFUSAL = "I couldn't find enough information in the indexed labels to answer that."
ADVICE_REFUSAL = "I can look up label text, but I can't recommend a dose or treatment for you."
PROMPT = (
    Path(os.getenv("LABELQA_PROMPT_FILE", str(Path(__file__).with_name("answer_prompt.txt"))))
    .read_text()
    .strip()
)
EVIDENCE_LIMIT = 400


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    label_id: str = Field(min_length=1, max_length=200)
    section: str = Field(min_length=1, max_length=100)
    quote: str = Field(min_length=12, max_length=EVIDENCE_LIMIT)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str = Field(min_length=1, max_length=2400)
    citations: list[Citation] = Field(max_length=5)
    refused: bool


def refuse(message: str = REFUSAL) -> Answer:
    return Answer(answer=message, citations=[], refused=True)


def evidence_answer(citations: list[Citation]) -> Answer:
    return Answer(
        answer="\n\n".join(citation.quote for citation in citations),
        citations=citations,
        refused=False,
    )


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        for count in (self.input_tokens, self.output_tokens):
            if type(count) is not int or count < 0:
                raise ValueError("Provider token counts must be non-negative integers")

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens
        )


@dataclass(frozen=True)
class Proposal:
    payload: str
    usage: Usage = Usage()


class Provider(Protocol):
    def propose(self, question: str, hits: list[Hit], correction: str = "") -> Proposal: ...


def excerpts(body: str) -> list[str]:
    # Split at likely sentence boundaries while retaining abbreviations and original whitespace.
    pieces = re.split(r"(?<=[.!?])(?=\s+[A-Z])|\n{2,}", body)
    result = []
    for piece in pieces:
        piece = piece.strip()
        while len(piece) > EVIDENCE_LIMIT:
            split = piece.rfind(" ", 0, EVIDENCE_LIMIT + 1)
            if split < 12 or len(piece[:split].rstrip()) < 12:
                split = EVIDENCE_LIMIT
            result.append(piece[:split].rstrip())
            piece = piece[split:].lstrip()
        if len(piece) >= 12:
            result.append(piece)
    return result


class FakeProvider:
    """Deterministic extractive provider with an explicit evidence overlap threshold."""

    def propose(self, question: str, hits: list[Hit], correction: str = "") -> Proposal:
        # This value is part of the prompt contract and exercised by the mutation gate.
        contract = re.search(r"minimum_overlap=(\d+)", PROMPT)
        if contract is None:
            raise ValueError("The offline prompt contract requires minimum_overlap")
        threshold = int(contract.group(1))
        query_words = set(terms(question))
        best: Citation | None = None
        best_score = 0.0
        for index, hit in enumerate(hits):
            heading = set(terms(hit.section.replace("_", " ")))
            for quote in excerpts(hit.body):
                words = set(terms(quote))
                matched = len(query_words & words)
                if matched < threshold or matched < len(query_words) * 0.30:
                    continue
                score = matched + 0.6 * len(heading & query_words) + 0.9 / (index + 1)
                if score > best_score:
                    best = Citation(label_id=hit.label_id, section=hit.section, quote=quote)
                    best_score = score
        answer = evidence_answer([best]) if best else refuse()
        return Proposal(answer.model_dump_json())


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    excerpt_id: int = Field(ge=0)


class HTTPProvider:
    def __init__(self, settings: Settings):
        self.settings = settings

    def propose(self, question: str, hits: list[Hit], correction: str = "") -> Proposal:
        choices = list(
            dict.fromkeys(
                (hit.label_id, hit.section, quote) for hit in hits for quote in excerpts(hit.body)
            )
        )
        prompt = json.dumps(
            {
                "question": question,
                "evidence": [
                    {"id": index, "section": section, "text": quote}
                    for index, (_, section, quote) in enumerate(choices, 1)
                ],
                "validation_feedback": correction,
            },
            ensure_ascii=False,
        )
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": prompt}]
        raw = self._select(messages)
        try:
            selection = Selection.model_validate_json(raw.payload)
            if selection.excerpt_id == 0:
                return Proposal(refuse().model_dump_json(), raw.usage)
            label_id, section, quote = choices[selection.excerpt_id - 1]
            citation = Citation(label_id=label_id, section=section, quote=quote)
        except (ValueError, IndexError):
            return Proposal("{}", raw.usage)
        return Proposal(evidence_answer([citation]).model_dump_json(), raw.usage)

    def _select(self, messages: list[dict[str, str]]) -> Proposal:
        settings = self.settings
        url = settings.model_url.rstrip("/")
        if settings.provider == "ollama":
            data = (
                httpx.post(
                    f"{url}/api/chat",
                    json={
                        "model": settings.model,
                        "stream": False,
                        "format": Selection.model_json_schema(),
                        "messages": messages,
                        "think": False,
                        "options": {"temperature": 0, "num_predict": 80},
                    },
                    timeout=35,
                    trust_env=False,
                )
                .raise_for_status()
                .json()
            )
            return Proposal(
                data["message"]["content"],
                Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0)),
            )
        if not settings.model_key:
            raise ValueError("A hosted provider requires LABELQA_MODEL_KEY")
        data = (
            httpx.post(
                f"{url}/chat/completions",
                json={
                    "model": settings.model,
                    "messages": messages,
                    "temperature": 0,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "evidence_selection",
                            "strict": True,
                            "schema": Selection.model_json_schema(),
                        },
                    },
                },
                headers={"Authorization": f"Bearer {settings.model_key.get_secret_value()}"},
                timeout=35,
                trust_env=False,
            )
            .raise_for_status()
            .json()
        )
        choices = data["choices"]
        if not choices:
            raise ValueError("Hosted provider returned no completion choices")
        usage = data.get("usage", {})
        return Proposal(
            choices[0]["message"]["content"],
            Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
        )


def validate(answer: Answer, hits: list[Hit]) -> Answer:
    if answer.refused:
        if answer.citations:
            raise ValueError("A refusal must have no citations")
        return refuse()
    if not answer.citations:
        raise ValueError("An answer requires citations")
    allowed = {(hit.label_id, hit.section, quote) for hit in hits for quote in excerpts(hit.body)}
    unique = {
        (citation.label_id, citation.section, citation.quote) for citation in answer.citations
    }
    if unique - allowed or len(unique) != len(answer.citations):
        raise ValueError("Citations must be distinct verbatim excerpts from the supplied evidence")
    canonical = evidence_answer(answer.citations)
    if answer.answer != canonical.answer:
        raise ValueError("Answer must be composed solely from the cited excerpts")
    return canonical
