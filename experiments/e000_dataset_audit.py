import hashlib
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

MEDREASON = ROOT / "data/raw/ours_quality_33000.jsonl"
PUBMEDQA = ROOT / "data/raw/ori_pqal.json"

OUTPUT = ROOT / "results/e000_dataset_audit.json"


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    with PUBMEDQA.open(encoding="utf-8") as f:
        pqa = json.load(f)

    pqa_questions = {
        normalize(row["QUESTION"])
        for row in pqa.values()
    }

    pqa_ids = {str(key) for key in pqa}

    sources = Counter()
    question_counts = Counter()
    overlaps = Counter()
    candidate_id_overlaps = Counter()
    labels = Counter()
    missing_fields = Counter()

    required = [
        "dataset_name",
        "id_in_dataset",
        "question",
        "answer",
        "reasoning",
        "options",
    ]

    total = 0

    for row in pqa.values():
        labels[row.get("final_decision", "UNKNOWN")] += 1

    with MEDREASON.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            total += 1

            source = row.get("dataset_name", "UNKNOWN")
            sources[source] += 1

            for field in required:
                if field not in row or row[field] is None:
                    missing_fields[field] += 1

            question = normalize(row.get("question") or "")

            if question:
                question_counts[question] += 1

                if question in pqa_questions:
                    overlaps[source] += 1

            if source in (
                "pubmedqa",
                "pubmedqa_artificial",
                "pubmedqa_unlabeled",
            ):
                if str(row.get("id_in_dataset")) in pqa_ids:
                    candidate_id_overlaps[source] += 1

    report = {
        "experiment": "E000",
        "medreason": {
            "sha256": sha256(MEDREASON),
            "total_rows": total,
            "source_distribution": dict(sources),
            "unique_normalized_questions": len(question_counts),
            "duplicate_question_groups": sum(
                count > 1 for count in question_counts.values()
            ),
            "missing_fields": dict(missing_fields),
        },
        "pubmedqa": {
            "sha256": sha256(PUBMEDQA),
            "total_rows": len(pqa),
            "label_distribution": dict(labels),
        },
        "cross_dataset_overlap": {
            "exact_normalized_question_matches": sum(
                overlaps.values()
            ),
            "question_matches_by_source": dict(overlaps),
            "candidate_id_matches_by_source": dict(
                candidate_id_overlaps
            ),
        },
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
