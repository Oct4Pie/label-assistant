from labelqa.store import Hit
from scripts.evaluate import Reference, evidence_hit, gate, recall, summarize


def test_gate_rejects_negative_case_that_refuses_but_still_cites():
    row = {
        "kind": "unsupported",
        "correct": False,
        "refused": True,
        "citations": 1,
        "invalid": 0,
        "retrieval": {},
        "stage_ms": {},
        "elapsed_ms": 1,
        "provider_ms": 0,
        "cost_usd": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }

    report = summarize([row])
    assert report["refused_unanswerable"] == 0
    assert gate({"postgres/hybrid/fake": report}) == [
        "postgres/hybrid/fake: unanswerable question answered"
    ]


def test_recall_and_phrase_evidence_distinguish_revision_section_and_cutoff():
    reference = Reference(label_id="r2", section="warnings", phrase="sentinel warning")
    hits = [
        Hit(1, "r1", "warnings", "The sentinel warning is in this older revision."),
        Hit(2, "r2", "boxed_warning", "The sentinel warning is in a sibling section."),
        Hit(3, "r2", "warnings", "The expected section is present without the phrase."),
        Hit(4, "r2", "warnings", "This passage contains the SENTINEL WARNING."),
    ]
    assert recall(hits, [reference], 2) == 0
    assert recall(hits, [reference], 3) == 1
    assert not evidence_hit(hits, [reference], 3)
    assert evidence_hit(hits, [reference], 4)


def test_quality_gate_enforces_thresholds_without_rounding():
    run = "postgres/rerank/fake"
    boundary = {
        "answerable": 20,
        "correct_answers": 15,
        "false_refusals": 2,
        "unanswerable": 5,
        "refused_unanswerable": 5,
        "invalid_citations": 0,
        "retrieval": {"rerank": {"recall_at_5": 0.95}},
    }
    assert gate({run: boundary}) == []
    broken = {
        **boundary,
        "correct_answers": 14,
        "false_refusals": 3,
        "invalid_citations": 1,
        "retrieval": {"rerank": {"recall_at_5": 0.949}},
    }
    assert gate({run: broken}) == [
        f"{run}: 1 invalid citations",
        f"{run}: correctness below 75%",
        f"{run}: recall@5 below 95%",
        f"{run}: false refusals exceed 10%",
    ]
