"""Optional remote extraction of candidate statements, with explicit opt-in."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/extracted_dags_50.json"
MODEL = "@cf/meta/llama-3.1-8b-instruct-fast"


def parse_response(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    data = json.loads(text)
    selected = {}
    for field in ("evidence_nodes", "intermediate_conclusions"):
        items = data[field]
        if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            raise ValueError("Expected string lists")
        selected[field] = items
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--limit", type=int, choices=range(1, 51), default=1, metavar="1-50")
    p.add_argument("--send-to-cloudflare", action="store_true",
                   help="Send authorized question and reasoning text to Cloudflare")
    args = p.parse_args()
    if not args.send_to_cloudflare:
        p.error("No request sent. Explicit --send-to-cloudflare is required.")
    if OUTPUT.exists():
        p.error("Move the prior extraction before running again.")
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not (account and token):
        p.error("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN locally.")
    from openai import OpenAI
    client = OpenAI(api_key=token, base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1")
    rows = []
    with args.input.open(encoding="utf-8-sig") as source:
        for i, line in enumerate(source):
            if i >= args.limit:
                break
            try:
                item = json.loads(line)
                payload = {k: item[k] for k in ("question", "reasoning")}
                if not all(isinstance(v, str) and v.strip() for v in payload.values()):
                    raise ValueError("Missing text")
                response = client.chat.completions.create(
                    model=MODEL, temperature=0.1, max_tokens=800,
                    messages=[
                        {"role": "system", "content": "Extract statements from the supplied text. Return only a JSON object containing two arrays of strings named evidence_nodes and intermediate_conclusions."},
                        {"role": "user", "content": json.dumps(payload)},
                    ])
                rows.append({"id": i, **parse_response(response.choices[0].message.content)})
            except Exception as exc:
                raise SystemExit(f"Record {i} failed ({type(exc).__name__}). No output written.") from None
    if not rows:
        p.error("No records in input")
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as out:
        json.dump(rows, out, indent=2)
    print(f"Saved {len(rows)} candidate records under results/")


if __name__ == "__main__":
    main()
