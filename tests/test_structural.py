import unittest

from src.verification.structural import (
    Rule,
    StructuralVerifier
)


class StructuralVerifierTests(unittest.TestCase):

    def test_joint_entailment(self):
        verifier = StructuralVerifier(
            facts={"A", "B"},
            rules=[Rule("R1", ("A", "B"), "C")]
        )
        self.assertEqual(
            verifier.verify("C")["prediction"],
            "entailment"
        )

    def test_missing_premise(self):
        verifier = StructuralVerifier(
            facts={"A"},
            rules=[Rule("R1", ("A", "B"), "C")]
        )
        self.assertEqual(
            verifier.verify("C")["prediction"],
            "neutral"
        )

    def test_reverse_implication(self):
        verifier = StructuralVerifier(
            facts={"B"},
            rules=[Rule("R1", ("A",), "B")]
        )
        self.assertEqual(
            verifier.verify("A")["prediction"],
            "neutral"
        )

    def test_multi_hop(self):
        verifier = StructuralVerifier(
            facts={"A"},
            rules=[
                Rule("R1", ("A",), "B"),
                Rule("R2", ("B",), "C")
            ]
        )
        self.assertEqual(
            verifier.verify("C")["prediction"],
            "entailment"
        )

    def test_contradiction(self):
        verifier = StructuralVerifier(
            facts={"not:A"},
            rules=[]
        )
        self.assertEqual(
            verifier.verify("A")["prediction"],
            "contradiction"
        )

    def test_necessary_condition(self):
        verifier = StructuralVerifier(
            facts={"not:eligible"},
            rules=[
                Rule("R1", ("approved",), "eligible")
            ]
        )
        self.assertEqual(
            verifier.verify("approved")["prediction"],
            "contradiction"
        )

    def test_alternative_support(self):
        verifier = StructuralVerifier(
            facts={"A"},
            rules=[
                Rule("R1", ("A",), "C"),
                Rule("R2", ("B",), "C")
            ]
        )
        self.assertEqual(
            verifier.verify("C")["prediction"],
            "entailment"
        )

    def test_conflicting_support(self):
        verifier = StructuralVerifier(
            facts={"A", "not:A"},
            rules=[]
        )
        self.assertEqual(
            verifier.verify("A")["prediction"],
            "conflict"
        )

    def test_proof_trace(self):
        verifier = StructuralVerifier(
            facts={"A", "B"},
            rules=[Rule("R1", ("A", "B"), "C")]
        )

        result = verifier.verify("C")

        self.assertEqual(
            result["proofs"]["C"]["rule_id"],
            "R1"
        )
        self.assertEqual(
            result["proofs"]["C"]["premises"],
            ["A", "B"]
        )


if __name__ == "__main__":
    unittest.main()
