"""Translate openFDA bulk payloads to immutable sections and contiguous passages."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import ijson

SECTIONS = (
    "indications_and_usage",
    "dosage_and_administration",
    "dosage_forms_and_strengths",
    "contraindications",
    "boxed_warning",
    "warnings",
    "warnings_and_cautions",
    "precautions",
    "adverse_reactions",
    "drug_interactions",
    "use_in_specific_populations",
    "pregnancy",
    "pediatric_use",
    "geriatric_use",
    "overdosage",
    "description",
    "clinical_pharmacology",
    "mechanism_of_action",
    "pharmacokinetics",
    "clinical_studies",
    "how_supplied",
    "storage_and_handling",
    "information_for_patients",
    "patient_medication_information",
)


@dataclass(frozen=True)
class Label:
    id: str
    set_id: str
    version: int
    effective: date
    aliases: tuple[str, ...]
    sections: dict[str, str]


def records(path: Path) -> Iterator[dict]:
    if is_zipfile(path):
        with ZipFile(path) as archive:
            (name,) = (name for name in archive.namelist() if name.endswith(".json"))
            with archive.open(name) as stream:
                yield from ijson.items(stream, "results.item")
    else:
        with path.open("rb") as stream:
            yield from ijson.items(stream, "results.item")


def read_labels(path: Path) -> Iterator[Label]:
    for record in records(path):
        label = parse_label(record)
        if label is not None:
            yield label


def normalize_name(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def parse_label(record: dict) -> Label | None:
    fda = record.get("openfda", {})
    aliases = {
        normalize_name(name)
        for key in ("brand_name", "generic_name", "substance_name")
        for name in fda.get(key, [])
        if normalize_name(name)
    }
    sections = {
        key: "\n\n".join(value.strip() for value in record[key] if value.strip())
        for key in SECTIONS
        if record.get(key)
    }
    sections = {key: value for key, value in sections.items() if value}
    if not (aliases and sections):
        return None
    try:
        return Label(
            record["id"],
            record["set_id"],
            int(record["version"]),
            datetime.strptime(record["effective_time"], "%Y%m%d").date(),
            tuple(sorted(aliases)),
            sections,
        )
    except (KeyError, ValueError):
        return None


def passages(text: str, target: int = 880, overlap: int = 140) -> Iterator[str]:
    """Keep offsets implicit by slicing the unmodified text at word boundaries."""
    words = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(words):
        end = start + 1
        while end < len(words) and words[end].end() - words[start].start() <= target:
            end += 1
        yield text[words[start].start() : words[end - 1].end()]
        if end == len(words):
            return
        next_start = end
        while next_start > start + 1:
            if words[end - 1].end() - words[next_start - 1].start() > overlap:
                break
            next_start -= 1
        start = next_start


def source_metadata(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)["source"]
