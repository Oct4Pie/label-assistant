"""Fine-tune a public tiny BERT section classifier, register it and export ONNX."""

import argparse
import hashlib
import json
import os
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HOME", str(Path(".local/huggingface").resolve()))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mlflow
import mlflow.onnx
import onnx
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from labelqa.onnx_ranker import OnnxRanker
from labelqa.policy import drug_scope

BASE_MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
GOLDEN = Path("eval/golden.jsonl")


def download_weights(root: Path) -> Path:
    directory = root / "base"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "config.json", "vocab.txt"):
        destination = directory / name
        if not destination.exists():
            temporary = destination.with_suffix(".part")
            url = f"https://huggingface.co/{BASE_MODEL}/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                temporary.write_bytes(response.read())
            temporary.replace(destination)
    return directory


class Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(".local/ranker"))
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    root = args.output.resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    base = download_weights(root)
    torch.set_num_threads(args.threads)
    set_seed(42)
    cases = [json.loads(line) for line in GOLDEN.read_text().splitlines()]
    train = [case for case in cases if case["split"] == "train" and case["references"]]
    held = [case for case in cases if case["split"] == "held_out" and case["references"]]
    if not train or not held or {row["drug"] for row in train} & {row["drug"] for row in held}:
        raise ValueError("Training and evaluation require disjoint drug groups")
    sections = sorted({row["references"][0]["section"] for row in train})

    def question(case: dict) -> str:
        scope = drug_scope(case["question"], [case["drug"]], case["drug"])
        if scope is None:
            raise ValueError(f"Unscoped training fixture: {case['id']}")
        return scope[1]

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        num_labels=len(sections),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["query", "value"],
        ),
    ).to(args.device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.002,
    )
    tracking = f"sqlite:///{root / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking)
    experiment = "labelqa-section-classifier-onnx"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "base": BASE_MODEL,
                "revision": REVISION,
                "seed": 42,
                "device": args.device,
                "epochs": args.epochs,
                "lora_rank": 8,
                "train_cases": len(train),
                "held_out_cases": len(held),
                "golden_sha256": hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
                "held_out_drugs": ",".join(sorted({row["drug"] for row in held})),
            }
        )
        start = time.perf_counter()
        model.train()
        for epoch in range(args.epochs):
            loss_sum = 0.0
            for indices in torch.randperm(len(train)).split(8):
                batch = [train[index] for index in indices.tolist()]
                tokens = tokenizer(
                    [question(row) for row in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=96,
                ).to(args.device)
                targets = torch.tensor(
                    [sections.index(row["references"][0]["section"]) for row in batch],
                    device=args.device,
                )
                optimizer.zero_grad()
                loss = model(**tokens, labels=targets).loss
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach().item() * len(batch)
            mlflow.log_metric("train_loss", loss_sum / len(train), step=epoch)
        seconds = time.perf_counter() - start
        mlflow.log_metric("train_seconds", seconds)

        merged = model.merge_and_unload().cpu().eval()
        tokens = tokenizer("renal function warnings", return_tensors="pt")
        inputs = (tokens.input_ids, tokens.attention_mask)
        axes = {key: {0: "batch", 1: "sequence"} for key in ("input_ids", "attention_mask")}
        torch.onnx.export(
            Export(merged).eval(),
            inputs,
            str(args.output / "ranker.onnx"),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={**axes, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        tokenizer_files = tokenizer.save_pretrained(args.output)
        (args.output / "sections.json").write_text(json.dumps(sections))
        ranker = OnnxRanker(args.output)
        for test_question in (
            "renal function warnings",
            "What contraindications appear in this section of the label?",
            "interaction " * 120,
        ):
            encoded = tokenizer(test_question, return_tensors="pt", truncation=True, max_length=96)
            served_tokens = ranker.tokenizer.encode(test_question)
            assert served_tokens.ids == encoded.input_ids[0].tolist()
            assert served_tokens.attention_mask == encoded.attention_mask[0].tolist()
            parity_inputs = {
                name: encoded[name].numpy() for name in ("input_ids", "attention_mask")
            }
            onnx_logits = ranker.session.run(["logits"], parity_inputs)[0]
            with torch.inference_mode():
                torch.testing.assert_close(
                    torch.from_numpy(onnx_logits),
                    Export(merged)(encoded.input_ids, encoded.attention_mask),
                    atol=1e-4,
                    rtol=1e-4,
                )
        correct = 0
        for row in held:
            scores = ranker.predict(question(row))
            correct += max(scores, key=lambda key: scores[key]) == row["references"][0]["section"]
        mlflow.log_metric("held_out_section_accuracy", correct / len(held))
        model_name = "labelqa-section-classifier"
        info = mlflow.onnx.log_model(
            onnx.load(args.output / "ranker.onnx"),
            name="onnx",
            extra_files=[
                str(path)
                for path in (*map(Path, tokenizer_files), args.output / "sections.json")
                if path.is_file()
            ],
            pip_requirements=[
                f"{package}=={version(package)}" for package in ("onnx", "onnxruntime", "numpy")
            ],
            save_as_external_data=False,
        )
        registered = mlflow.register_model(info.model_uri, model_name)
        mlflow.tracking.MlflowClient().set_registered_model_alias(
            "labelqa-section-classifier",
            "candidate",
            registered.version,
        )
        print(
            json.dumps(
                {
                    "run_id": run.info.run_id,
                    "model_version": registered.version,
                    "training_seconds": seconds,
                    "held_out_correct": correct,
                    "held_out_total": len(held),
                    "device": args.device,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
