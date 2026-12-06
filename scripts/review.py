"""Prepare a blinded human spot-check sheet or score completed annotations."""

import argparse
import csv
import json
import random
from pathlib import Path

from scripts.evaluate import load_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--run", default="postgres/rerank/fake")
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.report.read_text())["cases"][args.run]
    automated = {row["id"]: row["correct"] for row in rows}
    if args.score:
        with args.sheet.open(newline="") as stream:
            decisions = list(csv.DictReader(stream))
        if not decisions or len({row["id"] for row in decisions}) != len(decisions):
            parser.error("review must contain distinct cases")
        if any(
            row["human_correct"] not in {"0", "1"} or row["id"] not in automated
            for row in decisions
        ):
            parser.error("provide a 0 or 1 human_correct value for every reviewed case")
        values = [(automated[row["id"]], row["human_correct"] == "1") for row in decisions]
        total = len(values)
        agreement = sum(a == b for a, b in values) / total
        auto_yes = sum(a for a, _ in values) / total
        human_yes = sum(b for _, b in values) / total
        chance = auto_yes * human_yes + (1 - auto_yes) * (1 - human_yes)
        print(f"Agreement {agreement:.1%} ({round(total * agreement)}/{total})")
        print(
            f"Cohen's kappa {(agreement - chance) / (1 - chance):.3f}"
            if chance != 1
            else "Cohen's kappa undefined because both graders used one class"
        )
        return

    cases = {case.id: case for case in load_cases("all")}
    groups = [
        [row for row in rows if row["kind"] == "answerable" and row["correct"]],
        [row for row in rows if row["kind"] == "answerable" and not row["correct"]],
        [row for row in rows if row["kind"] != "answerable"],
    ]
    rng = random.Random(42)
    sample = [row for group in groups for row in rng.sample(group, min(len(group), 6))]
    rng.shuffle(sample)
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    with args.sheet.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["id", "question", "answer", "refused", "citations", "human_correct", "notes"]
        )
        for row in sample:
            output = row["answer"]
            writer.writerow(
                [
                    row["id"],
                    cases[row["id"]].question,
                    output["answer"],
                    output["refused"],
                    json.dumps(output["citations"]),
                    "",
                    "",
                ]
            )
    print(f"Wrote {len(sample)} cases to {args.sheet}")


if __name__ == "__main__":
    main()
