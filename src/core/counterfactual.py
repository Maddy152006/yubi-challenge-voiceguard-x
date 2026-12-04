
class CounterfactualEngine:

    @staticmethod
    def explain(violations):

        explanations = []
        seen = set()

        for violation in violations:

            key = (
                violation.policy_id,
                violation.event_id,
            )

            if key in seen:
                continue

            seen.add(key)

            explanations.append({
                "policy_id": violation.policy_id,
                "event_id": violation.event_id,
                "severity": violation.severity.value,
                "observed_failure": violation.explanation,
                "required_change": (
                    violation.corrective_action
                ),
            })

        return explanations
