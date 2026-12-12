"""Restore the exact openFDA demo corpus using revision IDs and content digests."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from labelqa.corpus import records
from scripts.files import atomic_output

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "manifest.json"
SNAPSHOT = MANIFEST.with_name("pinned-labels.json.gz")
SAMPLE = Path(".local/sample.json")


def fingerprint(record: dict) -> str:
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def verify(document: dict, manifest: dict) -> dict:
    expected = {row["id"]: row["sha256"] for row in manifest["records"]}
    fetched = {row["id"]: row for row in document["results"] if row["id"] in expected}
    bad = [
        key
        for key, sha256 in expected.items()
        if key not in fetched or fingerprint(fetched[key]) != sha256
    ]
    if bad:
        raise ValueError(f"Missing or changed pinned openFDA revisions: {', '.join(bad)}")
    return {"source": manifest["source"], "results": [fetched[key] for key in expected]}


def restore(output: Path, bulk: Path | None = None) -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if bulk is not None:
        expected = {row["id"] for row in manifest["records"]}
        found = {}
        for row in records(bulk):
            if row["id"] in expected:
                found[row["id"]] = row
            if len(found) == len(expected):
                break
        document = {"results": list(found.values())}
    elif output.exists():
        document = json.loads(output.read_text(encoding="utf-8"))
    else:
        with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as snapshot:
            document = json.load(snapshot)
    verified = verify(document, manifest)
    with atomic_output(output) as partial:
        partial.write_text(
            json.dumps(verified, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return len(verified["results"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SAMPLE)
    parser.add_argument("--bulk", type=Path, help="Restore from a cached bulk partition")
    args = parser.parse_args()
    try:
        count = restore(args.output, args.bulk)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(
            1,
            f"Cannot restore the pinned sample: {error}\n"
            "Use --bulk with the original archived partition to rebuild the sample.\n",
        )
    print(f"Verified {count} pinned openFDA labels in {args.output}")


if __name__ == "__main__":
    main()
