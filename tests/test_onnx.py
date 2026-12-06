import os
from pathlib import Path

import pytest

from labelqa.onnx_ranker import OnnxRanker
from labelqa.store import Hit


def test_registered_onnx_bundle_runs_and_preserves_hits():
    directory = os.getenv("LABELQA_TEST_ONNX_DIR")
    if not directory:
        pytest.skip("Set LABELQA_TEST_ONNX_DIR to a trained or restored ONNX bundle")
    ranker = OnnxRanker(Path(directory))
    scores = ranker.predict("contraindications and hypersensitivity")
    assert sum(scores.values()) == pytest.approx(1.0)
    hits = [
        Hit(1, "a", "contraindications", "hypersensitivity"),
        Hit(2, "a", "drug_interactions", "An example interaction."),
    ]
    assert set(ranker.rerank("contraindications", hits)) == set(hits)
