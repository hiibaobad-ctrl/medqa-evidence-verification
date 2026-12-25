import json
from pathlib import Path
import unittest
from demo import run, Rule, StructuralVerifier
from scripts.dag_extractor import parse_response
from scripts.evaluate_graphs import score_graph


class PublicTests(unittest.TestCase):
    def test_four_states(self):
        for case, label in zip(("complete","missing","opposed","conflict"),
                               ("entailment","neutral","contradiction","conflict")):
            self.assertEqual(run(case)["prediction"], label)

    def test_trace(self):
        proofs = run("complete")["proofs"]
        self.assertEqual(proofs["release"]["premises"], ["verified", "review_signed"])
        self.assertEqual(proofs["verified"]["rule_id"], "R1")

    def test_no_self_support(self):
        rules = [Rule("one", ("A",), "B"), Rule("two", ("B",), "A")]
        self.assertEqual(StructuralVerifier([], rules).verify("B")["prediction"], "neutral")

    def test_contraposition_needs_other_premise(self):
        rule = Rule("one", ("A", "B"), "C")
        for facts, label in [(["not:C"], "neutral"), (["not:C", "B"], "contradiction")]:
            self.assertEqual(StructuralVerifier(facts, [rule]).verify("A")["prediction"], label)

    def test_parser_filters_extra_fields(self):
        raw = {"evidence_nodes":["A"],"intermediate_conclusions":["B"],"question":"example"}
        self.assertNotIn("question", parse_response("```json\n" + json.dumps(raw) + "\n```"))

    def test_reject_malformed_output(self):
        with self.assertRaises(ValueError):
            parse_response('{"evidence_nodes":"A","intermediate_conclusions":[]}')

    def test_missing_evidence(self):
        self.assertIsNone(score_graph({"evidence_nodes":[],"intermediate_conclusions":["B"]}, None))

    def test_separate_pairs(self):
        def predict(pair, truncation):
            self.assertEqual(pair["text"], "A")
            return [{"label":"entailment","score":0.8 if pair["text_pair"]=="B" else 0.5}]
        self.assertEqual(score_graph({"evidence_nodes":["A"],"intermediate_conclusions":["B","C"]}, predict), 0.5)

    def test_synthetic_labels(self):
        for path in (Path(__file__).resolve().parents[1] / "examples").glob("*.json"):
            rows = json.loads(path.read_text())
            self.assertEqual({row["gold"] for row in rows},{"entailment","contradiction","neutral"})
