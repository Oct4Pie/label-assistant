import json
from pathlib import Path

import numpy as np

from labelqa.store import Hit


class OnnxRanker:
    """Promote passages in a section predicted from the question."""

    def __init__(self, directory: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=96)
        self.tokenizer.no_padding()
        self.sections: list[str] = json.loads((directory / "sections.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "ranker.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, question: str) -> dict[str, float]:
        tokens = self.tokenizer.encode(question)
        features = {
            "input_ids": np.array([tokens.ids], dtype=np.int64),
            "attention_mask": np.array([tokens.attention_mask], dtype=np.int64),
        }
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
