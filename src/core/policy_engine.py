
from pathlib import Path

import yaml

from src.core.schemas import Severity


DEFAULT_POLICY_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "policies.yaml"
)


class PolicyEngine:

    def __init__(self, policy_path=None):
        path = Path(
            policy_path or DEFAULT_POLICY_PATH
        )

        with path.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        if not isinstance(self.config, dict):
            raise ValueError("Invalid policy configuration")

        self.version = self.config["version"]
        self.settings = self.config["settings"]
        self.policies = self.config["policies"]

        self._validate()

    def _validate(self):
        if not self.policies:
            raise ValueError("No policies configured")

        for policy_id, policy in self.policies.items():
            required = {
                "name",
                "severity",
                "enabled",
                "description",
            }

            if not required.issubset(policy):
                raise ValueError(
                    f"Incomplete policy: {policy_id}"
                )

            Severity(policy["severity"])

            if not isinstance(policy["enabled"], bool):
                raise ValueError(
                    f"Invalid enabled flag: {policy_id}"
                )

        for key in (
            "consent_expiry_seconds",
            "identity_expiry_seconds",
        ):
            value = self.settings[key]

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"Invalid setting: {key}"
                )

        if self.settings.get("fail_closed") is not True:
            raise ValueError(
                "Fail-closed verification is required"
            )

    def get_policy(self, policy_id):
        if policy_id not in self.policies:
            raise KeyError(
                f"Unknown policy: {policy_id}"
            )

        return self.policies[policy_id].copy()

    def is_enabled(self, policy_id):
        return self.get_policy(policy_id)["enabled"]

    def get_severity(self, policy_id):
        return Severity(
            self.get_policy(policy_id)["severity"]
        )

    def get_setting(self, key):
        return self.settings[key]

    def list_policies(self):
        return {
            key: value.copy()
            for key, value in self.policies.items()
        }
