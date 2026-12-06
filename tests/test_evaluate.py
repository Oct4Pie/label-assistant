from scripts.evaluate import gate, summarize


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
