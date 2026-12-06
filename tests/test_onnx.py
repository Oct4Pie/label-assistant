import json

import onnx
import pytest
from onnx import TensorProto, helper
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from labelqa.onnx_ranker import OnnxRanker
from labelqa.store import Hit


@pytest.fixture
def local_bundle(tmp_path):
    # A tokenizer and tiny graph exercise the real CPU runtime without trained weights.
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "contraindications", "interactions"]
    tokenizer = Tokenizer(models.WordPiece({token: i for i, token in enumerate(vocab)}))
    tokenizer.normalizer = normalizers.BertNormalizer()
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    sections = ["contraindications", "drug_interactions"]
    (tmp_path / "sections.json").write_text(json.dumps(sections))
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, [1, "tokens"])
        for name in ("input_ids", "attention_mask")
    ]
    output = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])
    weights = helper.make_tensor("weights", TensorProto.FLOAT, [7, 2], [0] * 10 + [8, -8, -8, 8])
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["weights", "input_ids"], ["token_logits"]),
            helper.make_node("ReduceSum", ["token_logits", "axes"], ["logits"], keepdims=0),
        ],
        "section_test",
        inputs,
        [output],
        [weights, helper.make_tensor("axes", TensorProto.INT64, [1], [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, tmp_path / "ranker.onnx")
    return tmp_path


def test_onnx_promotes_question_section_through_real_runtime(local_bundle):
    ranker = OnnxRanker(local_bundle)
    contraindication = Hit(1, "r1", "contraindications", "Example contraindication.")
    interaction = Hit(2, "r1", "drug_interactions", "Example interaction.")
    hits = [interaction, contraindication]
    assert ranker.rerank("contraindications", hits) == [contraindication, interaction]
    assert ranker.rerank("interactions", hits[::-1]) == [interaction, contraindication]
    assert len(ranker.tokenizer.encode("interactions " * 200).ids) == 96
