"""Materialize a versioned local MLflow model for ONNX Runtime serving."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from labelqa.onnx_ranker import OnnxRanker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path(".local/mlflow.db"))
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mlflow.set_tracking_uri(f"sqlite:///{args.database.resolve()}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("output must be a new directory")
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        downloaded = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/labelqa-section-classifier/{args.version}",
                dst_path=temporary,
            )
        )
        bundle = Path(temporary) / "bundle"
        shutil.copytree(downloaded / "extra_files", bundle)
        shutil.copy2(downloaded / "model.onnx", bundle / "ranker.onnx")
        OnnxRanker(bundle).predict("label interaction")
        bundle.rename(args.output)
    print(f"Materialized model version {args.version} in {args.output}")


if __name__ == "__main__":
    main()
