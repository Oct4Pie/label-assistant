import re
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from labelqa.answer import Citation, excerpts
from labelqa.corpus import passages
from labelqa.search import fuse
from labelqa.store import Hit


@given(
    words=st.lists(st.text(alphabet="abcéμ123—,<>", min_size=1, max_size=22), max_size=35),
    gaps=st.lists(st.sampled_from([" ", "\n\n", "\t", "  \n", "\u2003"]), min_size=1, max_size=8),
    target=st.integers(min_value=1, max_value=80),
    overlap=st.integers(min_value=0, max_value=100),
)
def test_passages_cover_ordered_words_with_exact_source_whitespace(words, gaps, target, overlap):
    # Unique token prefixes let us check exactly which source words every slice covers.
    tokens = [f"{index}:{word}" for index, word in enumerate(words)]
    source = "\t" + "".join(word + gaps[i % len(gaps)] for i, word in enumerate(tokens))
    chunks = list(passages(source, target=target, overlap=overlap))
    if not tokens:
        assert chunks == []
        return
    spans = list(re.finditer(r"\S+", source))
    previous_start = previous_end = -1
    for chunk in chunks:
        indices = [int(token.split(":")[0]) for token in chunk.split()]
        first, last = indices[0], indices[-1]
        assert previous_start < first <= previous_end + 1
        assert last >= previous_end
        if first <= previous_end:
            assert spans[previous_end].end() - spans[first].start() <= overlap
        assert chunk == source[spans[first].start() : spans[last].end()]
        assert len(chunk) <= target or first == last
        if last + 1 < len(spans):
            assert spans[last + 1].end() - spans[first].start() > target
        previous_start, previous_end = first, last
    assert previous_end == len(tokens) - 1


@given(
    first=st.lists(st.integers(min_value=1, max_value=10), unique=True),
    second=st.lists(st.integers(min_value=1, max_value=10), unique=True),
)
def test_fusion_matches_reciprocal_rank_and_is_independent_of_backend_order(first, second):
    hits = {i: Hit(i, "revision", "warnings", f"warning {i}") for i in first + second}
    scores = {
        i: sum(
            Fraction(1, 60 + ranking.index(i) + 1) for ranking in (first, second) if i in ranking
        )
        for i in hits
    }
    expected = [hits[i] for i in sorted(hits, key=lambda i: (-scores[i], i))]
    rankings = [[hits[i] for i in ranking] for ranking in (first, second)]
    assert fuse(rankings) == fuse(rankings[::-1]) == expected


@pytest.mark.parametrize(
    "length,quote_lengths",
    [(11, []), (12, [12]), (400, [400]), (401, [400]), (412, [400, 12])],
)
def test_unbroken_extracts_fit_citation_limits(length, quote_lengths):
    body = ("µéΩ" * length)[:length]
    quotes = excerpts(body)
    assert [len(quote) for quote in quotes] == quote_lengths
    assert body.startswith("".join(quotes))
    for quote in quotes:
        assert Citation(label_id="revision", section="warnings", quote=quote).quote == quote
