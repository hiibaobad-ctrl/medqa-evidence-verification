# Experiment guide

Run commands from the repository root. Keep external data in `data/` and generated files in `results/`. Both paths are ignored by Git. Check staged files before committing.

## E000 · Data audit and pilot splits

Obtain [MedReason](https://huggingface.co/datasets/UCSC-VLAA/MedReason) and [PubMedQA](https://github.com/pubmedqa/pubmedqa) from their maintainers under their respective terms. Place the MedReason JSONL at `data/raw/ours_quality_33000.jsonl` and the labeled PubMedQA JSON object at `data/raw/ori_pqal.json`.

```bash
python experiments/e000_dataset_audit.py
python experiments/e000_create_splits.py
```

The audit normalizes Unicode, case and whitespace to check exact matches. Paraphrases may remain. The split script excludes three PubMedQA source labels, samples one row per normalized question and draws 60 development, 30 calibration and 60 held-out examples with seed 42. The split manifest references row indices. Keep the original file order. These scripts do not generate the NLI pairs.

## E001 and E002 · Paired NLI baselines

Use a fresh virtual environment and install the optional packages. Models download on first use. The four commands run on CPU.

```bash
python -m pip install -r requirements-nli.txt
python experiments/e001_nli_baseline.py --demo
python experiments/e001b_deberta_baseline.py --demo
python experiments/e002_pubmedbert.py --demo
python experiments/e002_deberta.py --demo
```

| Checkpoint | E001 | E002 |
| --- | --- | --- |
| [PubMedBERT](https://huggingface.co/pritamdeka/PubMedBERT-MNLI-MedNLI) | Controlled pairs | Contrastive pairs |
| [DeBERTa](https://huggingface.co/cross-encoder/nli-deberta-v3-small) | Same controlled pairs | Same contrastive pairs |

The two [example files](../examples) each have three invented cases for checking the interface. They cannot support a model ranking. Demo reports use a `demo_` prefix. For a full experiment, omit `--demo` and supply your own local JSON arrays at `data/processed/e001_controlled_nli.json` and `data/processed/e002_contrastive.json`. Each row needs `id`, `category`, `premise`, `hypothesis` and `gold`. Valid gold labels are entailment, neutral and contradiction.

Compare models on identical IDs and inspect class-specific errors before interpreting overall accuracy. The reports include the input text, model revision when available, library versions, per-case scores and latency. Keep them local. Dependency ranges describe a setup path, not a frozen replication environment.

## Optional remote extraction

The structural demo and NLI pair experiments do not invoke the extractor. This separate script sends **question and reasoning text to Cloudflare** using an OpenAI-compatible client. Use only authorized synthetic text. Keep credentials in environment variables `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Service usage may incur charges.

Create a local file `data/synthetic.jsonl` containing this one JSON line.

```json
{"question":"Was the seal checked?","reasoning":"The log records an intact seal. The check was completed."}
```

```bash
python -m pip install -r requirements-extraction.txt -r requirements-nli.txt
python scripts/dag_extractor.py --input data/synthetic.jsonl --limit 1 --send-to-cloudflare
python scripts/evaluate_graphs.py
```

The extractor saves candidate evidence and conclusions in `results/extracted_dags_50.json`. The legacy filename refers to the maximum batch size. Move this file before another run. The evaluator pairs the pooled evidence with each conclusion and counts entailment predictions with a score above 0.5. The fraction is undefined for empty inputs. See `results/evaluated_graphs_50.json`. This measure has no gold annotation and cannot verify individual graph edges.
