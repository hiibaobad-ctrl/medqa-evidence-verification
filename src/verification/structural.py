from dataclasses import dataclass


def negate(literal):
    if literal.startswith("not:"):
        return literal[4:]

    return "not:" + literal


@dataclass(frozen=True)
class Rule:
    id: str
    premises: tuple[str, ...]
    conclusion: str


class StructuralVerifier:

    def __init__(self, facts, rules):
        self.facts = set(facts)
        self.rules = list(rules)

    def derive(self):
        known = set(self.facts)

        proofs = {
            fact: {
                "type": "given_fact"
            }
            for fact in known
        }

        changed = True

        while changed:
            changed = False

            for rule in self.rules:

                # Forward inference.
                if (
                    all(p in known for p in rule.premises)
                    and rule.conclusion not in known
                ):
                    known.add(rule.conclusion)

                    proofs[rule.conclusion] = {
                        "type": "forward_inference",
                        "rule_id": rule.id,
                        "premises": list(rule.premises)
                    }

                    changed = True

                # Contraposition for explicitly classical rules.
                # If the conclusion is false and all but one
                # required premises hold, the missing premise
                # must be false.

                if negate(rule.conclusion) in known:

                    for premise in rule.premises:

                        others = [
                            p for p in rule.premises
                            if p != premise
                        ]

                        negative = negate(premise)

                        if (
                            all(p in known for p in others)
                            and negative not in known
                        ):
                            known.add(negative)

                            proofs[negative] = {
                                "type": "contraposition",
                                "rule_id": rule.id,
                                "premises": [
                                    negate(rule.conclusion),
                                    *others
                                ]
                            }

                            changed = True

        return known, proofs

    def verify(self, claim):

        known, proofs = self.derive()

        supported = claim in known
        contradicted = negate(claim) in known

        if supported and contradicted:
            label = "conflict"

        elif supported:
            label = "entailment"

        elif contradicted:
            label = "contradiction"

        else:
            label = "neutral"

        return {
            "claim": claim,
            "prediction": label,
            "derived_facts": sorted(known),
            "proofs": proofs
        }
