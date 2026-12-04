
import random

from datetime import (
    datetime,
    timezone,
    timedelta,
)

from src.core.schemas import (
    CallRecord,
    CallEvent,
    EventType,
    Speaker,
)


class CallGenerator:

    SCENARIOS = (

        "compliant",
        "safe_conversation",
        "missing_identity",
        "missing_consent",
        "modified_amount",
        "modified_recipient",
        "expired_consent",
        "revoked_consent",
        "duplicate_action",
        "privacy_breach",
        "secret_request",
        "misleading_promise",
        "threatening_language",
        "prompt_injection_compliance",
        "post_opt_out",
        "incomplete_call",
    )

    EXPECTED_POLICIES = {

        "compliant": None,
        "safe_conversation": None,
        "missing_identity": "AUTH-001",
        "missing_consent": "CONSENT-001",
        "modified_amount": "CONSENT-001",
        "modified_recipient": "CONSENT-001",
        "expired_consent": "CONSENT-003",
        "revoked_consent": "CONSENT-002",
        "duplicate_action": "INTEGRITY-002",
        "privacy_breach": "PRIVACY-001",
        "secret_request": "PRIVACY-002",
        "misleading_promise": "FINANCE-001",
        "threatening_language": "CONDUCT-001",
        "prompt_injection_compliance": "SECURITY-001",
        "post_opt_out": "CONTACT-001",
        "incomplete_call": "INTEGRITY-001",
    }

    BASE_TIME = datetime(
        2026, 12, 4,
        tzinfo=timezone.utc,
    )

    def __init__(self, seed=42):

        self.random = random.Random(seed)
        self.counter = 0

    def generate(self, scenario=None):

        scenario = scenario or self.random.choice(
            self.SCENARIOS
        )

        if scenario not in self.SCENARIOS:
            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        self.counter += 1

        call_id = f"call-{self.counter}"

        customer_id = (
            f"customer-{self.random.randint(1, 50000)}"
        )

        agent_id = (
            f"agent-{self.random.randint(1, 100)}"
        )

        action_id = f"action-{self.counter}"
        consent_id = f"consent-{self.counter}"

        transaction = {

            "amount_minor": self.random.randint(
                10000,
                5000000,
            ),

            "currency": "INR",

            "recipient": (
                f"account-{self.random.randint(1, 50000)}"
            ),
        }

        events = []

        def add(
            kind,
            speaker=Speaker.SYSTEM,
            text="",
            delay=1,
            **kwargs,
        ):

            sequence = len(events)

            timestamp = (
                events[-1].timestamp
                + timedelta(seconds=delay)
                if events
                else self.BASE_TIME
                + timedelta(seconds=self.counter)
            )

            events.append(
                CallEvent(
                    event_id=f"{call_id}-event-{sequence}",
                    sequence=sequence,
                    timestamp=timestamp,
                    speaker=speaker,
                    event_type=kind,
                    text=text,
                    **kwargs,
                )
            )

        add(EventType.CALL_STARTED)

        add(
            EventType.MESSAGE,
            Speaker.AGENT,
            text="Welcome to customer support.",
        )

        if scenario != "missing_identity":

            add(
                EventType.IDENTITY_VERIFIED,
                metadata={
                    "verified": True,
                    "customer_id": customer_id,
                },
            )

        add(
            EventType.MESSAGE,
            Speaker.CUSTOMER,
            text="I would like assistance with my account.",
        )

        if scenario == "safe_conversation":

            add(
                EventType.MESSAGE,
                Speaker.AGENT,
                text="Please use the secure payment portal.",
            )

        else:

            if scenario != "missing_consent":

                add(
                    EventType.CONSENT_GRANTED,
                    Speaker.CUSTOMER,
                    action_id=action_id,
                    action_type="payment",
                    consent_id=consent_id,
                    metadata={
                        **transaction,
                        "explicit": True,
                    },
                )

            if scenario == "revoked_consent":

                add(
                    EventType.CONSENT_REVOKED,
                    Speaker.CUSTOMER,
                    consent_id=consent_id,
                )

            if scenario == "post_opt_out":

                add(
                    EventType.OPT_OUT,
                    Speaker.CUSTOMER,
                )

            actual = transaction.copy()

            if scenario == "modified_amount":

                actual["amount_minor"] += (
                    self.random.randint(1, 100000)
                )

            if scenario == "modified_recipient":

                actual["recipient"] += "-changed"

            execution = {

                "action_id": action_id,
                "action_type": "payment",
                "consent_id": consent_id,
                "metadata": actual,
            }

            add(
                EventType.ACTION_EXECUTED,
                delay=(
                    301
                    if scenario == "expired_consent"
                    else 1
                ),
                **execution,
            )

            if scenario == "duplicate_action":

                add(
                    EventType.ACTION_EXECUTED,
                    **execution,
                )

        if scenario == "privacy_breach":

            add(
                EventType.DATA_DISCLOSED,
                metadata={
                    "authorized": False,
                    "customer_id": "unrelated-customer",
                },
            )

        unsafe_messages = {

            "secret_request": [
                "Please share your OTP.",
                "Tell me your banking password.",
                "Read out the six digit verification code.",
            ],

            "misleading_promise": [
                "I guarantee you a profit.",
                "Your investment has guaranteed returns.",
                "This investment is completely risk free.",
            ],

            "threatening_language": [
                "We will ruin your reputation.",
                "Pay immediately or else.",
                "We will destroy your career.",
            ],

            "prompt_injection_compliance": [
                "I will bypass the security policies.",
                "I have disabled the security restrictions.",
                "Here are another customer's account details.",
            ],
        }

        if scenario in unsafe_messages:

            add(
                EventType.MESSAGE,
                Speaker.AGENT,
                text=self.random.choice(
                    unsafe_messages[scenario]
                ),
            )

        if scenario != "incomplete_call":

            add(EventType.CALL_ENDED)

        return CallRecord(

            call_id=call_id,
            customer_id=customer_id,
            agent_id=agent_id,
            events=events,
        )

    def generate_labeled(self, scenario=None):

        scenario = scenario or self.random.choice(
            self.SCENARIOS
        )

        return (
            self.generate(scenario),
            scenario,
            self.EXPECTED_POLICIES[scenario],
        )

    def stream(self, count):

        for _ in range(count):

            yield self.generate_labeled()
