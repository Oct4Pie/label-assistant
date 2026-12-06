"""Download a bulk partition and extract a reproducible, bounded subset."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from labelqa.corpus import records
from scripts.files import atomic_output

MANIFEST = "https://api.fda.gov/download.json"
DEFAULT_DRUGS = (
    "metformin,amlodipine,losartan,atorvastatin,bupropion,sertraline,gabapentin,"
    "omeprazole,lisinopril,clopidogrel,levothyroxine,fluoxetine,ibuprofen,"
    "amoxicillin,montelukast,warfarin"
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Custom archive path (requires --sha256)")
    parser.add_argument("--partition", type=int, default=1)
    parser.add_argument("--url", help="Override the partition URL")
    parser.add_argument("--export-date", help="Export date for a pinned partition override")
    parser.add_argument("--sha256", help="Require a specific partition checksum")
    parser.add_argument("--drugs", default=DEFAULT_DRUGS)
    parser.add_argument("--output", type=Path, default=Path(".local/fresh-sample.json"))
    args = parser.parse_args()
    wanted = {drug.strip().lower() for drug in args.drugs.split(",") if drug.strip()}
    if args.partition < 1 or not wanted:
        parser.error("choose a positive partition number and at least one drug")
    if args.cache and not args.sha256:
        parser.error("--cache requires --sha256 to verify archive provenance")
    export_date = args.export_date
    if args.url:
        url = args.url
    else:
        with urllib.request.urlopen(MANIFEST, timeout=30) as response:
            manifest = json.load(response)["results"]["drug"]["label"]
        if args.partition > len(manifest["partitions"]):
            parser.error("partition exceeds the number of available archives")
        url = manifest["partitions"][args.partition - 1]["file"]
        export_date = manifest["export_date"]
    cache_key = hashlib.sha256(f"{export_date}\n{url}".encode()).hexdigest()[:16]
    cache = args.cache or Path(".local/downloads") / f"{cache_key}.zip"
    if not cache.exists():
        with atomic_output(cache) as partial:
            with urllib.request.urlopen(url, timeout=90) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output)
            if args.sha256 and (checksum := digest(partial)) != args.sha256:
                parser.error(f"partition checksum differs: {checksum}")
    checksum = digest(cache)
    if args.sha256 and checksum != args.sha256:
        parser.error(f"partition checksum differs: {checksum}")

    selected: dict[str, dict] = {}
    for record in records(cache):
        fda = record.get("openfda", {})
        generic = {name.lower() for name in fda.get("generic_name", [])}
        for name in generic & wanted:
            if name in selected or not record.get("set_id"):
                continue
            if not (record.get("warnings") or record.get("warnings_and_cautions")):
                continue
            if all(
                record.get(section)
                for section in (
                    "indications_and_usage",
                    "dosage_and_administration",
                    "drug_interactions",
                    "contraindications",
                )
            ):
                selected[name] = record
        if selected.keys() == wanted:
            break
    if missing := wanted - selected.keys():
        print("Missing:", ", ".join(sorted(missing)))
    document = {
        "source": {
            "url": url,
            "sha256": checksum,
            "export_date": export_date,
            "selection": "first eligible record for each listed exact generic name",
            "requested_generics": sorted(wanted),
        },
        "results": [selected[name] for name in sorted(selected)],
    }
    with atomic_output(args.output) as partial:
        partial.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"Selected {len(selected)} labels into {args.output}")


if __name__ == "__main__":
    main()
