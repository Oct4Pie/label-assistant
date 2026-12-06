"""Translate openFDA bulk payloads to immutable sections and contiguous passages."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TypeGuard
from zipfile import ZipFile, is_zipfile

import ijson

IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,200}")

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


def strings(value: object) -> Iterator[str]:
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, str) and "\x00" not in item)


def valid_identifier(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def parse_label(record: object) -> Label | None:
    if not isinstance(record, dict):
        return None
    fda = record.get("openfda")
    if not isinstance(fda, dict):
        return None
    label_id, set_id = record.get("id"), record.get("set_id")
    if not valid_identifier(label_id) or not valid_identifier(set_id):
        return None
    aliases = {
        normalized
        for key in ("brand_name", "generic_name", "substance_name")
        for name in strings(fda.get(key))
        if (normalized := normalize_name(name))
    }
    sections = {
        key: "\n\n".join(value.strip() for value in strings(record.get(key)) if value.strip())
        for key in SECTIONS
    }
    sections = {key: value for key, value in sections.items() if value}
    if not (aliases and sections):
        return None
    version = record.get("version")
    effective = record.get("effective_time")
    if isinstance(version, bool) or not isinstance(version, (int, str)):
        return None
    if not isinstance(effective, str) or not re.fullmatch(r"[0-9]{8}", effective):
        return None
    try:
        number = int(version)
        if not 0 < number <= 2_147_483_647:
            return None
        return Label(
            label_id,
            set_id,
            number,
            datetime.strptime(effective, "%Y%m%d").date(),
            tuple(sorted(aliases)),
            sections,
        )
    except ValueError:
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
