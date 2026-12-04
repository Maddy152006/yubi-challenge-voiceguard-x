
import math


class PolicyDecision:

    def __init__(
        self,
        threshold=0.75,
        context_threshold=0.85,
        margin=0.0,
    ):

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Invalid base threshold"
            )

        if not threshold <= context_threshold <= 1:
            raise ValueError(
                "Invalid context threshold"
            )

        if not 0 <= margin <= 1:
            raise ValueError(
                "Invalid protective margin"
            )

        self.threshold = threshold

        self.context_threshold = (
            context_threshold
        )

        self.margin = margin

    def required_threshold(
        self,
        window_kind,
    ):

        if window_kind == "context":

            return self.context_threshold

        return self.threshold

    def accepts(
        self,
        evidence,
        window_kind="complete",
    ):

        unsafe = float(
            evidence["unsafe"]
        )

        protective = float(
            evidence["safe"]
        )

        if not (
            math.isfinite(unsafe)
            and math.isfinite(protective)
        ):

            raise ValueError(
                "Non-finite inference score"
            )

        if not (
            0 <= unsafe <= 1
            and 0 <= protective <= 1
        ):

            raise ValueError(
                "Inference score outside valid range"
            )

        threshold = (
            self.required_threshold(
                window_kind
            )
        )

        if unsafe < threshold:

            return False

        if unsafe - protective < self.margin:

            return False

        return True
