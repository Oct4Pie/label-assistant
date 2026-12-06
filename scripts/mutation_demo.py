"""Prove the smoke gate rejects a deliberately over-restrictive prompt change."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    workspace = Path(".local")
    workspace.mkdir(exist_ok=True)
    prompt = Path("labelqa/answer_prompt.txt").read_text()
    broken = prompt.replace("minimum_overlap=2", "minimum_overlap=99")
    if broken == prompt:
        raise RuntimeError("Prompt contract changed. Update the deliberate mutation.")
    with TemporaryDirectory(dir=workspace) as directory:
        override = Path(directory) / "prompt.txt"
        override.write_text(broken)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate",
                "--split",
                "smoke",
                "--strategy",
                "rerank",
                "--gate",
                "--output",
                str(workspace / "eval-mutated.json"),
            ],
            env={**os.environ, "LABELQA_PROMPT_FILE": str(override.resolve())},
            check=False,
            capture_output=True,
            text=True,
        )
    print(result.stdout, end="")
    print(result.stderr, end="")
    if result.returncode != 1 or "correctness below" not in result.stderr:
        raise SystemExit("Mutation did not fail the correctness gate as expected")
    print("Mutation rejected by the correctness gate")


if __name__ == "__main__":
    main()
