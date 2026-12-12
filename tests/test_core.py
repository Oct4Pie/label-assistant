import json
from pathlib import Path

import pytest

from labelqa.corpus import parse_label, passages, read_labels
from labelqa.policy import drug_scope
from labelqa.search import fuse
from labelqa.store import Hit
from scripts.bootstrap import MANIFEST, SAMPLE, restore, verify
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


def test_drug_scope_prefers_longest_alias():
    aliases = ["metformin", "metformin hydrochloride", "warfarin"]
    assert drug_scope("Metformin-hydrochloride warnings", aliases, None) == (
        "metformin hydrochloride",
        "  warnings",
    )
    assert drug_scope("metformins", aliases, None) is None
    assert drug_scope("metformin versus warfarin", aliases, None) is None


def test_explicit_scope_keeps_interaction_subject():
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


def test_restore_from_bundled_snapshot(tmp_path):
    destination = tmp_path / "sample.json"
    assert restore(destination) == 12
    assert destination.read_bytes() == SAMPLE.read_bytes()


def test_bulk_restore_keeps_sample_on_failure(tmp_path, monkeypatch):
    from zipfile import ZipFile

    import scripts.bootstrap as bootstrap

    pinned = {
        "id": "r1",
        "set_id": "set-1",
        "version": "2",
        "effective_time": "20261205",
        "openfda": {"generic_name": ["EXAMPLE hydrochloride"]},
        "warnings": ["Line A.\nLine B.", "Note µ and &."],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "source": "test archive",
        "records": [{"id": "r1", "sha256": bootstrap.fingerprint(pinned)}],
    }
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(bootstrap, "MANIFEST", manifest_path)
    archive = tmp_path / "partition.zip"
    output = tmp_path / "sample.json"

    def write_archive(record):
        with ZipFile(archive, "w") as zip_file:
            zip_file.writestr("nested/README.txt", "ignored")
            zip_file.writestr(
                "nested/labels.json", json.dumps({"results": [{"id": "extra"}, record]})
            )

    write_archive(pinned)
    assert bootstrap.restore(output, archive) == 1
    saved = output.read_bytes()
    (label,) = list(read_labels(output))
    assert label.aliases == ("example hydrochloride",)
    assert label.sections == {"warnings": "Line A.\nLine B.\n\nNote µ and &."}

    for bad in ({**pinned, "id": "other"}, {**pinned, "warnings": ["edited"]}):
        write_archive(bad)
        with pytest.raises(ValueError, match="Missing or changed pinned.*r1"):
            bootstrap.restore(output, archive)
        assert output.read_bytes() == saved
        assert not output.with_suffix(".part").exists()


def test_hash_collisions_can_have_opposite_signs():
    from labelqa.word_vectors import hash_words

    # These words hash to the same bucket with opposite independent signs.
    assert hash_words("token34 token50") == "[" + ",".join(["0"] * 384) + "]"


def test_concurrent_restore_is_atomic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    destination = tmp_path / "sample.json"
    destination.write_bytes(SAMPLE.read_bytes())
    with ThreadPoolExecutor(6) as workers:
        assert list(workers.map(restore, [destination] * 6)) == [12] * 6
    assert destination.read_bytes() == SAMPLE.read_bytes()
    assert list(tmp_path.iterdir()) == [destination]


def test_sampler_checks_cache_digest(tmp_path, monkeypatch):
    import sys
    from zipfile import ZipFile

    from scripts import sample

    monkeypatch.chdir(tmp_path)
    SAMPLE.parent.mkdir()
    pinned = "existing evaluation corpus"
    SAMPLE.write_text(pinned)
    archive = tmp_path / "partition.zip"
    record = {
        "set_id": "set-1",
        "openfda": {"generic_name": ["example"]},
        **{
            key: ["text"]
            for key in (
                "warnings",
                "indications_and_usage",
                "dosage_and_administration",
                "drug_interactions",
                "contraindications",
            )
        },
    }
    with ZipFile(archive, "w") as file:
        file.writestr("notes.txt", "ignored")
        file.writestr("labels.json", json.dumps({"results": [record]}))
    cmd = [
        "sample",
        "--cache",
        str(archive),
        "--url",
        "https://example.test/partition.zip",
        "--drugs",
        "example",
    ]
    monkeypatch.setattr(sys, "argv", cmd)
    with pytest.raises(SystemExit, match="2"):
        sample.main()
    monkeypatch.setattr(sys, "argv", [*cmd, "--sha256", sample.digest(archive)])
    sample.main()
    assert SAMPLE.read_text() == pinned
    fresh = json.loads(Path(".local/fresh-sample.json").read_text())
    assert fresh["source"]["sha256"] == sample.digest(archive)
    assert fresh["results"] == [record]


def test_parser_skips_malformed_fields():
    record = {
        "id": "r1",
        "set_id": "set-1",
        "version": "2",
        "effective_time": "20261205",
        "openfda": {"brand_name": "Not an array", "generic_name": [None, "EXAMPLE"]},
        "warnings": [None, "Exact text µ", "invalid\x00text"],
        "drug_interactions": "Not an array",
    }
    label = parse_label(record)
    assert label is not None
    assert label.aliases == ("example",)
    assert label.sections == {"warnings": "Exact text µ"}
    for invalid in (
        {"id": "not/a/path-segment"},
        {"openfda": None},
        {"version": 2**31},
        {"version": True},
        {"effective_time": "2026125"},
    ):
        assert parse_label({**record, **invalid}) is None
