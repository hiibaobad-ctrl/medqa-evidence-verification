# MedQA Evidence Verification

**Can a conclusion survive the loss of one supporting fact?**

An answer can sound convincing even when one step depends on missing evidence. This project studies that gap in medical question answering. It compares two ways of checking a claim. A rule engine records which facts support a conclusion. A natural language inference (NLI) model estimates whether a passage supports a statement.

**Hiba Obad** · Software Engineering, Sichuan University  
[Run the example](#run-the-example) · [Inspect the verifier](src/verification/structural.py) · [Experiment guide](docs/experiments.md)

## Run the example

From the repository root, use Python 3.10 or later. This example and the tests use only the standard library.

```bash
python demo.py
python demo.py --trace complete
python -m unittest discover -s tests -v
```

The synthetic example uses a fictional lab workflow. A sample passes verification if its barcode matches and its seal is intact. Release requires verification and a signed review in this example. No patient information or medical decisions are involved.

```mermaid
flowchart LR
    A[Barcode matches] --> R1{R1 · AND}
    B[Seal intact] --> R1
    R1 --> V[Verified]
    V --> R2{R2 · AND}
    S[Review signed] --> R2
    R2 --> C[Release]
    classDef given fill:#e6f2ff,stroke:#3869a3,color:#16335a
    classDef rule fill:#fff0d4,stroke:#be862d,color:#624315
    classDef derived fill:#d7f6ec,stroke:#298575,color:#134a3d
    class A,B,S given
    class R1,R2 rule
    class V,C derived
```

| Input case | What the verifier knows | Prediction for `release` |
| --- | --- | --- |
| `complete` | All three inputs are present | **entailment** |
| `missing` | The seal check is absent | **neutral** |
| `opposed` | Only the explicit fact `not:release` is given | **contradiction** |
| `conflict` | All three inputs and `not:release` are present | **conflict** |

Try `python demo.py --trace missing`. The seal is unknown, so R1 cannot establish verification. R2 cannot establish release, even though the review is signed. Missing evidence alone also gives no reason to infer a negative fact.

## How a proof is recorded

For a rule $p_1 \land \cdots \land p_k \rightarrow q$, the verifier adds $q$ once every premise is known. It also applies contraposition to every supplied rule. Given $\neg q$ and all premises except $p_i$, it adds $\neg p_i$. Supply strict implications only. A statistical association or a defeasible clinical guideline does not justify this operation.

Iteration ends when no new literals appear. Membership of the claim and its explicit negation in the resulting set determines the four labels above. Each derived literal keeps its first justification. Following those references gives an acyclic proof even if the input rules contain cycles. Conflicting facts can propagate through contraposition, so the proof identifies dependencies without resolving which source is correct.

## Research components

| Component | Input | Output |
| --- | --- | --- |
| [Structural verifier](src/verification/structural.py) | Explicit facts and rules | Four labels and proof traces |
| [E000](experiments/e000_dataset_audit.py) | Local benchmark records | Duplicate counts, overlap checks and a separate split manifest |
| [E001](experiments/e001_nli_baseline.py) and [E002](experiments/e002_deberta.py) | Premise and hypothesis pairs | Three NLI labels, confusion matrices and per-category scores |
| [Optional extraction](scripts/dag_extractor.py) and [evaluation](scripts/evaluate_graphs.py) | Authorized text | Candidate statements and model support fractions |

The text extractor produces lists of statements. Connecting them to explicit rules requires a separate modeling step. The NLI baselines have no conflict label. Their predictions measure model behavior and do not establish clinical correctness.

This public snapshot contains selected early experiments and synthetic examples. It excludes source datasets, original case outputs and later thesis experiments. See the [experiment guide](docs/experiments.md) for input formats and limitations.
