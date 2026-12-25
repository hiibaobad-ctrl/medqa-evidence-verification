import json
import time
import argparse
from pathlib import Path

import torch
import transformers

from collections import defaultdict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/e001_controlled_nli.json"
OUTPUT = ROOT / "results/e001b_deberta_baseline.json"

MODEL_ID = "cross-encoder/nli-deberta-v3-small"
LABELS = ["entailment", "neutral", "contradiction"]

parser = argparse.ArgumentParser()
parser.add_argument("--demo", action="store_true", help="Use the small synthetic fixture")
if parser.parse_args().demo:
    INPUT = ROOT / "examples/e001.json"
    OUTPUT = OUTPUT.with_name("demo_" + OUTPUT.name)
if not INPUT.exists():
    parser.error(f"Provide {INPUT.name} or use --demo")

torch.manual_seed(42)
torch.set_num_threads(4)

print("Loading tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID
)

model.to("cpu")
model.eval()

label_map = {
    int(key): value.lower()
    for key, value in model.config.id2label.items()
}

print("Model label mapping:", label_map)

if set(label_map.values()) != set(LABELS):
    raise RuntimeError(
        "Unexpected model labels. Verify mapping before evaluation."
    )

with INPUT.open(encoding="utf-8") as f:
    cases = json.load(f)

results = []
category_results = defaultdict(list)

for case in cases:

    started = time.perf_counter()

    inputs = tokenizer(
        case["premise"],
        case["hypothesis"],
        return_tensors="pt",
        truncation=True,
    )

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(
            logits, dim=-1
        )[0]

    scores = {
        label_map[i]: float(score)
        for i, score in enumerate(probabilities)
    }

    prediction = max(scores, key=scores.get)
    correct = prediction == case["gold"]

    latency = time.perf_counter() - started

    result = {
        **case,
        "prediction": prediction,
        "scores": scores,
        "correct": correct,
        "latency_seconds": latency
    }

    results.append(result)
    category_results[case["category"]].append(correct)

    status = "PASS" if correct else "FAIL"

    print(
        f"{case['id']} | {case['category']} | "
        f"gold={case['gold']} | "
        f"pred={prediction} | {status}"
    )

gold = [r["gold"] for r in results]
predictions = [r["prediction"] for r in results]

report = {
    "experiment": "E001-B",
    "model": MODEL_ID,
    "model_revision": getattr(
        model.config, "_commit_hash", None
    ),
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "device": "cpu",
    "sample_count": len(results),
    "accuracy": accuracy_score(gold, predictions),
    "classification_report": classification_report(
        gold,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix_labels": LABELS,
    "confusion_matrix": confusion_matrix(
        gold,
        predictions,
        labels=LABELS
    ).tolist(),
    "category_accuracy": {
        category: {
            "correct": sum(values),
            "total": len(values),
            "accuracy": sum(values) / len(values)
        }
        for category, values in category_results.items()
    },
    "results": results
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\n=== OVERALL RESULTS ===")

print("Accuracy:", report["accuracy"])

print("\n=== CATEGORY PERFORMANCE ===")

for category, metrics in report["category_accuracy"].items():
    print(
        category,
        f"{metrics['correct']}/{metrics['total']}"
    )

print("\n=== MISCLASSIFIED CASES ===")

for result in results:
    if not result["correct"]:
        print(result["id"], result["prediction"])

print("\nSaved:", OUTPUT)

