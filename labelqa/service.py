import logging
import time
from dataclasses import dataclass, field

import httpx
from prometheus_client import Counter, Histogram
from pydantic import ValidationError

from labelqa.answer import ADVICE_REFUSAL, Answer, Provider, Usage, refuse, validate
from labelqa.config import Settings
from labelqa.policy import ADVICE, INJECTION, drug_scope, evidence_covers_subject
from labelqa.search import Search, SearchTrace
from labelqa.store import Store

LOG = logging.getLogger("uvicorn.error.labelqa")
QUESTIONS = Counter("labelqa_questions", "Question outcomes", ["outcome", "provider"])
LATENCY = Histogram("labelqa_question_seconds", "Question processing latency")
STAGE = Histogram("labelqa_retrieval_stage_seconds", "Retrieval stage latency", ["stage"])
TOKENS = Counter("labelqa_provider_tokens", "Reported provider tokens", ["direction"])
COST = Counter("labelqa_provider_cost_usd", "Estimated marginal model charges in USD")
INVALID = Counter("labelqa_invalid_proposals", "Provider responses rejected by the evidence gate")


@dataclass
class Outcome:
    answer: Answer
    usage: Usage = field(default_factory=Usage)
    trace: SearchTrace = field(default_factory=SearchTrace)
    provider_ms: float = 0
    cost_usd: float = 0
    reason: str = "refused"


class Assistant:
    def __init__(self, settings: Settings, store: Store, search: Search, provider: Provider):
        self.settings = settings
        self.store = store
        self.search = search
        self.provider = provider

    def ask(self, question: str, drug: str | None = None) -> Outcome:
        start = time.perf_counter()
        outcome = self._answer(question, drug)
        duration = time.perf_counter() - start
        usage = outcome.usage
        settings = self.settings
        outcome.cost_usd = (
            usage.input_tokens * settings.input_usd_per_million
            + usage.output_tokens * settings.output_usd_per_million
        ) / 1_000_000
        QUESTIONS.labels(outcome.reason, settings.provider).inc()
        LATENCY.observe(duration)
        for stage, ms in outcome.trace.milliseconds.items():
            STAGE.labels(stage).observe(ms / 1000)
        TOKENS.labels("input").inc(usage.input_tokens)
        TOKENS.labels("output").inc(usage.output_tokens)
        COST.inc(outcome.cost_usd)
        LOG.info(
            "question outcome=%s provider=%s latency_ms=%.2f stages_ms=%s "
            "provider_ms=%.2f input_tokens=%d output_tokens=%d cost_usd=%.8f",
            outcome.reason,
            settings.provider,
            duration * 1000,
            outcome.trace.milliseconds,
            outcome.provider_ms,
            usage.input_tokens,
            usage.output_tokens,
            outcome.cost_usd,
        )
        return outcome

    def _answer(self, question: str, drug: str | None) -> Outcome:
        if ADVICE.search(question):
            return Outcome(refuse(ADVICE_REFUSAL), reason="advice")
        if INJECTION.search(question):
            return Outcome(refuse(), reason="injection")
        scope = drug_scope(question, self.store.aliases(), drug)
        if scope is None:
            return Outcome(refuse(), reason="scope")
        alias, query = scope
        try:
            hits, trace = self.search.retrieve(query, alias, self.settings.strategy)
        except httpx.HTTPError:
            LOG.warning("Keyword index unavailable")
            return Outcome(refuse(), reason="retrieval_error")
        hits = [hit for hit in hits if not INJECTION.search(hit.body)]
        if not hits:
            return Outcome(refuse(), trace=trace, reason="no_evidence")
        if not evidence_covers_subject(
            query,
            [hit.section.replace("_", " ") + " " + hit.body for hit in hits],
        ):
            return Outcome(refuse(), trace=trace, reason="unsupported_topic")
        usage = Usage()
        start = time.perf_counter()
        for correction in (
            "",
            "Previous output failed evidence validation. Select a valid excerpt or refuse.",
        ):
            try:
                proposal = self.provider.propose(query, hits, correction)
                usage += proposal.usage
                answer = validate(Answer.model_validate_json(proposal.payload), hits)
                return Outcome(
                    answer,
                    usage,
                    trace,
                    (time.perf_counter() - start) * 1000,
                    reason="refused" if answer.refused else "answered",
                )
            except (ValidationError, ValueError, KeyError, TypeError):
                INVALID.inc()
            except httpx.HTTPError:
                LOG.warning("Answer provider unavailable")
                break
        return Outcome(
            refuse(), usage, trace, (time.perf_counter() - start) * 1000, reason="provider_error"
        )
