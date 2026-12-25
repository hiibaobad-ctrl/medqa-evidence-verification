import json
import re
from pathlib import Path

# --- 1. Text Cleaning Module ---
def clean_medical_text(text):
    if not text:
        return ""
    
    # Remove extra spaces and newlines
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Expand common medical abbreviations to help the NLI model
    # (You can add more to this dictionary as you find them in error analysis)
    abbreviations = {
        r'\bBP\b': 'blood pressure',
        r'\bH\. pylori\b': 'Helicobacter pylori',
        r'\bGI\b': 'gastrointestinal',
        r'\bCNS\b': 'central nervous system',
        r'\bMI\b': 'myocardial infarction',
        r'\bRx\b': 'treatment',
        r'\bDx\b': 'diagnosis'
    }
    
    for abbr, full_text in abbreviations.items():
        text = re.sub(abbr, full_text, text, flags=re.IGNORECASE)
        
    return text

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "results/extracted_dags_50.json"
OUTPUT_FILE = ROOT / "results/evaluated_graphs_50.json"


def score_graph(graph, predict):
    evidence = clean_medical_text(" ".join(graph["evidence_nodes"]))
    claims = [clean_medical_text(c) for c in graph["intermediate_conclusions"] if c.strip()]
    if not evidence or not claims:
        return None
    supported = 0
    for claim in claims:
        response = predict({"text": evidence, "text_pair": claim}, truncation=True)
        result = response[0] if isinstance(response, list) else response
        label = result["label"].lower()
        if label not in {"entailment", "neutral", "contradiction"}:
            raise ValueError("Unrecognized NLI label mapping")
        supported += int(label == "entailment" and result["score"] > 0.5)
    return supported / len(claims)


def evaluate_graphs():
    graphs = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    from transformers import pipeline
    predict = pipeline("text-classification", model="pritamdeka/PubMedBERT-MNLI-MedNLI")
    results = [{"id": i, "support_fraction": score_graph(g, predict)}
               for i, g in enumerate(graphs)]
    OUTPUT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Scored {sum(r['support_fraction'] is not None for r in results)}/{len(results)} records")


if __name__ == "__main__":
    evaluate_graphs()
