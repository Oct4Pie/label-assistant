import json
from pathlib import Path

import pytest

from labelqa.corpus import passages, read_labels
from labelqa.policy import drug_scope
from labelqa.search import fuse
from labelqa.store import Hit
from scripts.bootstrap import MANIFEST, SAMPLE, verify
from scripts.evaluate import GOLDEN, load_cases
from scripts.golden import build


def test_frozen_corpus_and_golden_match():
    labels = list(read_labels(Path(".local/sample.json")))
    assert len(labels) == 12
    cases = load_cases("all")
    assert len(cases) >= 150
    assert len(cases) == len({case.id for case in cases})
    assert [case.model_dump() for case in cases] == build()
    assert {case.drug for case in cases if case.split == "train"}.isdisjoint(
        {case.drug for case in cases if case.split == "held_out"},
    )
    assert GOLDEN.exists()


def test_chunks_are_exact_contiguous_and_cover_source():
    text = " ".join(f"word{index}" for index in range(120))
    chunks = list(passages(text, 80, 24))
    assert all(chunk in text and len(chunk) <= 80 for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(text.split())
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_rrf_combines_rankings_and_deduplicates():
    a, b, c = (Hit(index, "id", "section", str(index)) for index in range(3))
    assert fuse([[a, b], [c, b]]) == [b, a, c]


def test_drug_scope_matches_longest_whole_alias_and_rejects_comparison():
    aliases = ["metformin", "metformin hydrochloride", "warfarin"]
    assert drug_scope("Metformin-hydrochloride warnings", aliases, None) == (
        "metformin hydrochloride",
        "  warnings",
    )
    assert drug_scope("metformins", aliases, None) is None
    assert drug_scope("metformin versus warfarin", aliases, None) is None


def test_explicit_drug_keeps_other_drug_as_interaction_subject():
    assert drug_scope(
        "What does metformin say about warfarin interactions?",
        ["metformin", "warfarin"],
        "metformin",
    ) == ("metformin", "What does   say about warfarin interactions?")


def test_sample_digest_detects_changed_revisions():
    document = json.loads(SAMPLE.read_text())
    manifest = json.loads(MANIFEST.read_text())
    assert verify(document, manifest) == document
    document["results"][0]["warnings_and_cautions"].append("Modified text")
    with pytest.raises(ValueError, match="Missing or changed pinned"):
        verify(document, manifest)
