"""Trace a synthetic sample-release decision. No network or data files."""
import argparse
import json
from src.verification.structural import Rule, StructuralVerifier

RULES = [
    Rule("R1", ("barcode_match", "seal_intact"), "verified"),
    Rule("R2", ("verified", "review_signed"), "release"),
]
CASES = {
    "complete": ["barcode_match", "seal_intact", "review_signed"],
    "missing": ["barcode_match", "review_signed"],
    "opposed": ["not:release"],
    "conflict": ["barcode_match", "seal_intact", "review_signed", "not:release"],
}


def run(case):
    return StructuralVerifier(CASES[case], RULES).verify("release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", choices=CASES)
    args = parser.parse_args()
    if args.trace:
        print(json.dumps(run(args.trace), indent=2, sort_keys=True))
    else:
        for name in CASES:
            print(f"{name:10} {run(name)['prediction']}")
