import json
from pathlib import Path

import numpy as np

from labelqa.store import Hit


class OnnxRanker:
    """Promote passages in a section predicted from the question."""

    def __init__(self, directory: Path):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.sections: list[str] = json.loads((directory / "sections.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "ranker.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, question: str) -> dict[str, float]:
        inputs = self.tokenizer(question, return_tensors="np", truncation=True, max_length=96)
        features = {name: inputs[name].astype(np.int64) for name in ("input_ids", "attention_mask")}
        logits = self.session.run(["logits"], features)[0][0]
        scores = np.exp(logits - max(logits))
        scores /= sum(scores)
        return dict(zip(self.sections, map(float, scores), strict=True))

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        probabilities = self.predict(question)
        return [
            hit
            for rank, hit in sorted(
                enumerate(hits),
                key=lambda pair: probabilities.get(pair[1].section, 0) + 0.8 / (pair[0] + 2),
                reverse=True,
            )
        ]
