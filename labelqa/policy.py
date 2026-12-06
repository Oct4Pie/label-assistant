import re

from labelqa.corpus import normalize_name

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
    if drug not in aliases or any(
        alias != drug and f" {drug} " not in f" {alias} " and f" {alias} " not in f" {drug} "
        for alias in maximal
    ):
        return None
    query = question
    for alias in {*maximal, drug}:
        pattern = r"\b" + r"[\W_]+".join(map(re.escape, alias.split())) + r"\b"
        query = re.sub(pattern, " ", query, flags=re.I)
    return drug, query
