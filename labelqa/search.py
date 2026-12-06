import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from labelqa.embedding import terms
from labelqa.store import Hit

KeywordSearch = Callable[[str, str, int], list[Hit]]
Reranker = Callable[[str, list[Hit]], list[Hit]]

SECTION_HINTS = {
    "indications_and_usage": ("indication", "indicated", "approved", "treat"),
    "contraindications": ("contraindicated", "contraindication", "contraindications"),
    "drug_interactions": ("interaction", "interactions", "interact", "coadministration"),
    "dosage_and_administration": ("recommended", "administration", "schedule", "titration"),
    "adverse_reactions": ("adverse", "reactions", "incidence"),
    "warnings_and_cautions": ("warning", "warnings", "monitor", "precautions"),
    "boxed_warning": ("boxed", "black box"),
    "how_supplied": ("supplied", "packaged", "bottles"),
    "storage_and_handling": ("storage", "store", "temperature"),
    "mechanism_of_action": ("mechanism", "action"),
    "overdosage": ("overdose", "overdosage"),
}


def lexical_rerank(question: str, hits: list[Hit]) -> list[Hit]:
    words = set(terms(question))
    bodies = [set(terms(hit.body)) for hit in hits]
    common = Counter(word for body in bodies for word in words & body)
    folded = " " + " ".join(question.lower().split()) + " "

    def score(position: int) -> float:
        hit = hits[position]
        heading = any(f" {term} " in folded for term in SECTION_HINTS.get(hit.section, ()))
        overlap = sum(math.log1p(len(hits) / common[word]) for word in words & bodies[position])
        return 2.8 * heading + overlap + 2 / (position + 2)

    return [hits[index] for index in sorted(range(len(hits)), key=score, reverse=True)]


def fuse(rankings: list[list[Hit]], constant: int = 60) -> list[Hit]:
    scores: dict[int, float] = {}
    hits: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1 / (constant + rank)
            hits[hit.id] = hit
    return [hits[key] for key in sorted(scores, key=lambda key: (-scores[key], key))]


@dataclass
class SearchTrace:
    stages: dict[str, list[Hit]] = field(default_factory=dict)
    milliseconds: dict[str, float] = field(default_factory=dict)

    def run(self, name: str, execute: Callable[[], list[Hit]]) -> list[Hit]:
        start = time.perf_counter()
        hits = execute()
        self.milliseconds[name] = (time.perf_counter() - start) * 1000
        self.stages[name] = hits
        return hits


@dataclass(frozen=True)
class Search:
    vector: KeywordSearch
    keyword: KeywordSearch
    reranker: Reranker = lexical_rerank
    candidate_limit: int = 24
    context_limit: int = 5

    def retrieve(self, query: str, drug: str, mode: str) -> tuple[list[Hit], SearchTrace]:
        trace = SearchTrace()
        vector = trace.run("vector", lambda: self.vector(query, drug, self.candidate_limit))
        if mode == "vector":
            return vector[: self.context_limit], trace
        keyword = trace.run("keyword", lambda: self.keyword(query, drug, self.candidate_limit))
        fused = trace.run("hybrid", lambda: fuse([vector, keyword]))
        if mode == "hybrid":
            return fused[: self.context_limit], trace
        ranked = trace.run("rerank", lambda: self.reranker(query, fused[: self.candidate_limit]))
        return ranked[: self.context_limit], trace
