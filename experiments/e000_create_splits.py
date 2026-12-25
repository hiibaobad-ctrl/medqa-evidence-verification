import json
import random
import hashlib
import re
import unicodedata
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/raw/ours_quality_33000.jsonl"
OUTPUT = ROOT / "data/processed/e000_pilot_manifest.json"

SEED = 42

EXCLUDED_SOURCES = {
    "pubmedqa",
    "pubmedqa_artificial",
    "pubmedqa_unlabeled",
}

SPLIT_SIZES = {
    "development": 60,
    "calibration": 30,
    "held_out": 60,
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text.casefold()).strip()


def question_hash(question):
    return hashlib.sha256(
        normalize(question).encode("utf-8")
    ).hexdigest()


def main():
    rng = random.Random(SEED)

    groups = defaultdict(list)
    excluded_count = 0

    with INPUT.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            row = json.loads(line)

            source = row["dataset_name"]

            if source in EXCLUDED_SOURCES:
                excluded_count += 1
                continue

            question = row.get("question")

            if not question:
                continue

            key = question_hash(question)

            groups[key].append({
                "row_index": index,
                "source": source,
                "source_id": row["id_in_dataset"],
                "question_hash": key,
            })

    by_source = defaultdict(list)

    for records in groups.values():
        # Keep one representative per exact question.
        selected = rng.choice(records)

        by_source[selected["source"]].append(selected)

    for records in by_source.values():
        rng.shuffle(records)

    manifest = {
        "experiment": "E000",
        "seed": SEED,
        "excluded_sources": sorted(EXCLUDED_SOURCES),
        "excluded_records": excluded_count,
        "unique_eligible_questions": len(groups),
        "splits": {},
    }

    for split, size in SPLIT_SIZES.items():
        selected = []

        # Source-balanced pilot sampling.
        while len(selected) < size:
            available = sorted(
                source for source, records in by_source.items()
                if records
            )

            if not available:
                raise RuntimeError("Insufficient eligible records")

            rng.shuffle(available)

            for source in available:
                if len(selected) >= size:
                    break

                selected.append(by_source[source].pop())

        manifest["splits"][split] = selected

        print(f"\n{split}: {len(selected)} samples")
        print(dict(Counter(r["source"] for r in selected)))

    all_hashes = [
        record["question_hash"]
        for records in manifest["splits"].values()
        for record in records
    ]

    assert len(all_hashes) == len(set(all_hashes))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nExact-question split overlap: 0")
    print("Manifest saved:", OUTPUT)


if __name__ == "__main__":
    main()
