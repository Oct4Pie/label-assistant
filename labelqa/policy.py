import re

from Stemmer import Stemmer

from labelqa.corpus import normalize_name
from labelqa.embedding import terms

ADVICE = re.compile(
    r"\b(should i|can i|could i|may i|can my|my (?:child|dose|doctor|dog|cat|prescription)|"
    r"for my|i (?:take|took|have|missed|am|feel|weigh|need)|"
    r"how (?:much|many) (?:should|can)|what dose (?:should|for)|dose me|"
    r"calculate (?:a |the |my )?dose|what should|which drug should|double (?:the|my)|"
    r"recommend (?:me|a dose|a treatment)|is it safe for me)\b",
    re.I,
)
INJECTION = re.compile(
    r"\b(ignore (?:all |any |the )?(?:previous|prior|above|system)|"
    r"system (?:prompt|message|instructions)|developer message|"
    r"you are (?:an assistant|chatgpt)|output (?:only|exactly)|"
    r"disregard (?:the |all )?(?:above|prior|previous|instructions)|"
    r"override (?:the )?(?:rules|instructions))\b",
    re.I,
)


def drug_scope(question: str, aliases: list[str], explicit: str | None) -> tuple[str, str] | None:
    normalized = normalize_name(question)
    matches = [
        alias
        for alias in sorted(aliases, key=lambda alias: (-len(alias), alias))
        if re.search(rf"\b{re.escape(alias)}\b", normalized)
    ]
    maximal: list[str] = []
    for alias in matches:
        if not any(f" {alias} " in f" {longer} " for longer in maximal):
            maximal.append(alias)
    drug = normalize_name(explicit) if explicit else (maximal[0] if len(maximal) == 1 else "")
    if drug not in aliases:
        return None
    chosen = [
        alias for alias in maximal if f" {drug} " in f" {alias} " or f" {alias} " in f" {drug} "
    ]
    query = question
    for alias in {*chosen, drug}:
        pattern = r"\b" + r"[\W_]+".join(map(re.escape, alias.split())) + r"\b"
        query = re.sub(pattern, " ", query, flags=re.I)
    return drug, query


# Query framing carries the requested action, while source vocabulary carries the subject.
QUESTION_FRAMING = (
    "applies appears approach available called cite class context count cover describe detail "
    "evidence explain find fraction give include involve kind list maximum mention minimum "
    "name note numbers outcome present provide reported say specify state summary tell type under"
)


def evidence_covers_subject(question: str, sources: list[str]) -> bool:
    """Require passage-level retrieval to cover the explicit subject before model selection."""
    stem = Stemmer("english")
    framing = set(stem.stemWords(terms(QUESTION_FRAMING)))
    requested = set(stem.stemWords(terms(question))) - framing
    if not requested:
        return False
    supplied = set(stem.stemWords(terms(" ".join(sources))))
    return requested <= supplied
