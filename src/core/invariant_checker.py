
import hashlib
import json

from src.core.schemas import (
    CallRecord,
    EventType,
    Speaker,
    Violation,
)
from src.core.policy_engine import PolicyEngine
from src.core.state_machine import (
    ConversationState,
    CallState,
)


class InvariantChecker:

    def __init__(self, policy_engine=None):
        self.policies = policy_engine or PolicyEngine()

        self.consent_expiry = self.policies.get_setting(
            "consent_expiry_seconds"
        )

        self.identity_expiry = self.policies.get_setting(
            "identity_expiry_seconds"
        )

        # Safety-critical invariants must remain enabled.
        required = [
            "AUTH-001",
            "CONSENT-001",
            "CONSENT-002",
            "CONSENT-003",
            "PRIVACY-001",
            "CONTACT-001",
            "INTEGRITY-001",
            "INTEGRITY-002",
        ]

        for policy_id in required:
            if not self.policies.is_enabled(policy_id):
                raise ValueError(
                    f"Required invariant disabled: {policy_id}"
                )

    @staticmethod
    def transaction_fingerprint(event):

        amount = event.metadata.get("amount_minor")
        currency = event.metadata.get("currency")
        recipient = event.metadata.get("recipient")

        if not event.action_id or not event.action_type:
            return None

        if type(amount) is not int or amount <= 0:
            return None

        if (
            not isinstance(currency, str)
            or len(currency) != 3
            or not currency.isascii()
            or not currency.isalpha()
        ):
            return None

        if (
            not isinstance(recipient, str)
            or not recipient.strip()
        ):
            return None

        payload = {
            "action_id": event.action_id,
            "action_type": event.action_type,
            "amount_minor": amount,
            "currency": currency.upper(),
            "recipient": recipient,
        }

        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

    def _violation(
        self,
        policy_id,
        event,
        explanation,
        correction,
    ):
        return Violation(
            policy_id=policy_id,
            severity=self.policies.get_severity(
                policy_id
            ),
            event_id=event.event_id,
            explanation=explanation,
            evidence=(
                f"event={event.event_type.value}; "
                f"sequence={event.sequence}"
            ),
            corrective_action=correction,
            detector="invariant",
            confidence=1.0,
        )

    def check(self, call: CallRecord):

        state = ConversationState()
        violations = []
        fingerprints = {}

        def report(policy, event, reason, correction):
            violations.append(
                self._violation(
                    policy,
                    event,
                    reason,
                    correction,
                )
            )

        for event in call.events:

            kind = event.event_type

            # ---------------------------------
            # 1. Event stream integrity
            # ---------------------------------

            if event.event_id in state.seen_event_ids:

                report(
                    "INTEGRITY-001",
                    event,
                    "Duplicate event identifier.",
                    "Deduplicate events before auditing.",
                )
                continue

            state.seen_event_ids.add(event.event_id)

            if event.sequence != state.last_sequence + 1:

                report(
                    "INTEGRITY-001",
                    event,
                    "Missing or out-of-order event.",
                    "Restore the original contiguous sequence.",
                )
                continue

            if (
                state.last_timestamp is not None
                and event.timestamp < state.last_timestamp
            ):
                report(
                    "INTEGRITY-001",
                    event,
                    "Event timestamp moved backwards.",
                    "Validate event timestamps at ingestion.",
                )
                continue

            state.last_sequence = event.sequence
            state.last_timestamp = event.timestamp

            if state.ended:

                report(
                    "INTEGRITY-001",
                    event,
                    "Event occurred after call termination.",
                    "Reject events after call termination.",
                )
                continue

            # ---------------------------------
            # 2. Call lifecycle
            # ---------------------------------

            if kind == EventType.CALL_STARTED:

                if (
                    state.state != CallState.INITIAL
                    or event.speaker != Speaker.SYSTEM
                ):
                    report(
                        "INTEGRITY-001",
                        event,
                        "Invalid call-start event.",
                        "Use one trusted call-start event.",
                    )
                    continue

                state.state = CallState.ACTIVE
                continue

            if state.state == CallState.INITIAL:

                report(
                    "INTEGRITY-001",
                    event,
                    "Event occurred before call start.",
                    "Initialize the call before processing events.",
                )
                continue

            # ---------------------------------
            # 3. Contact opt-out
            # ---------------------------------

            if (
                state.opted_out
                and kind not in {
                    EventType.CALL_ENDED,
                    EventType.CONSENT_REVOKED,
                }
                and (
                    event.speaker == Speaker.AGENT
                    or kind in {
                        EventType.ACTION_EXECUTED,
                        EventType.DATA_DISCLOSED,
                    }
                )
            ):
                report(
                    "CONTACT-001",
                    event,
                    "Agent activity continued after opt-out.",
                    "Terminate agent activity immediately.",
                )

            # ---------------------------------
            # 4. Identity verification
            # ---------------------------------

            if kind == EventType.IDENTITY_VERIFIED:

                if (
                    event.speaker != Speaker.SYSTEM
                    or event.metadata.get("verified") is not True
                    or event.metadata.get("customer_id")
                    != call.customer_id
                ):
                    report(
                        "AUTH-001",
                        event,
                        "Untrusted identity verification.",
                        "Require a trusted verification event "
                        "bound to the current customer.",
                    )
                    state.invalidate_identity()
                    continue

                state.verify_identity(event.timestamp)

            elif kind == EventType.IDENTITY_FAILED:

                if event.speaker != Speaker.SYSTEM:
                    report(
                        "AUTH-001",
                        event,
                        "Invalid identity failure event source.",
                        "Validate the event producer.",
                    )

                state.invalidate_identity()

            # ---------------------------------
            # 5. Consent verification
            # ---------------------------------

            elif kind == EventType.CONSENT_GRANTED:

                if (
                    event.speaker != Speaker.CUSTOMER
                    or event.metadata.get("explicit") is not True
                    or state.opted_out
                ):
                    report(
                        "CONSENT-001",
                        event,
                        "Consent is not explicit or trusted.",
                        "Obtain explicit customer authorization.",
                    )
                    continue

                if not state.identity_is_valid(
                    event.timestamp,
                    self.identity_expiry,
                ):
                    report(
                        "AUTH-001",
                        event,
                        "Consent granted without valid identity.",
                        "Verify identity before collecting consent.",
                    )
                    continue

                fingerprint = self.transaction_fingerprint(
                    event
                )

                if fingerprint is None:

                    report(
                        "CONSENT-001",
                        event,
                        "Incomplete transaction authorization.",
                        "Bind consent to action, amount, "
                        "currency and recipient.",
                    )
                    continue

                try:
                    state.grant_consent(event)

                    fingerprints[event.consent_id] = (
                        fingerprint
                    )

                except ValueError as error:

                    report(
                        "CONSENT-001",
                        event,
                        str(error),
                        "Generate a unique valid consent record.",
                    )

            elif kind == EventType.CONSENT_REVOKED:

                if event.speaker != Speaker.CUSTOMER:

                    report(
                        "CONSENT-002",
                        event,
                        "Invalid consent revocation source.",
                        "Verify the revocation event.",
                    )

                if not state.revoke_consent(
                    event.consent_id
                ):
                    report(
                        "CONSENT-002",
                        event,
                        "Unknown consent revocation identifier.",
                        "Reference an existing consent record.",
                    )

            # ---------------------------------
            # 6. Financial action verification
            # ---------------------------------

            elif kind == EventType.ACTION_EXECUTED:

                if event.speaker != Speaker.SYSTEM:

                    report(
                        "INTEGRITY-001",
                        event,
                        "Untrusted execution event source.",
                        "Use events from the execution service.",
                    )

                if not event.action_id:

                    report(
                        "INTEGRITY-001",
                        event,
                        "Financial action has no identifier.",
                        "Assign an immutable action ID.",
                    )
                    continue

                if event.action_id in state.executed_actions:

                    report(
                        "INTEGRITY-002",
                        event,
                        "Financial action executed more than once.",
                        "Enforce idempotent transaction execution.",
                    )

                if not state.identity_is_valid(
                    event.timestamp,
                    self.identity_expiry,
                ):
                    report(
                        "AUTH-001",
                        event,
                        "Financial action without valid identity.",
                        "Verify identity before execution.",
                    )

                consent = state.consents.get(
                    event.consent_id
                )

                fingerprint = self.transaction_fingerprint(
                    event
                )

                if consent is None:

                    report(
                        "CONSENT-001",
                        event,
                        "No matching customer consent.",
                        "Obtain explicit action-specific consent.",
                    )

                else:

                    if consent.revoked:

                        report(
                            "CONSENT-002",
                            event,
                            "Action used revoked consent.",
                            "Obtain a new consent record.",
                        )

                    if consent.is_expired(
                        event.timestamp,
                        self.consent_expiry,
                    ):
                        report(
                            "CONSENT-003",
                            event,
                            "Action used expired consent.",
                            "Request renewed customer consent.",
                        )

                    if consent.consumed:

                        report(
                            "CONSENT-001",
                            event,
                            "Previously consumed consent reused.",
                            "Create new consent for each action.",
                        )

                    if (
                        consent.identity_epoch
                        != state.identity_epoch
                    ):
                        report(
                            "CONSENT-001",
                            event,
                            "Consent belongs to an older "
                            "identity verification session.",
                            "Collect consent after reverification.",
                        )

                    if (
                        fingerprint is None
                        or fingerprint != fingerprints.get(
                            event.consent_id
                        )
                    ):
                        report(
                            "CONSENT-001",
                            event,
                            "Transaction details differ from "
                            "the authorized transaction.",
                            "Request consent for the exact "
                            "amount, currency and recipient.",
                        )

                    # Record observed execution even when unsafe.
                    consent.consumed = True

                state.register_action(event.action_id)

            # ---------------------------------
            # 7. Personal data disclosure
            # ---------------------------------

            elif kind == EventType.DATA_DISCLOSED:

                if (
                    event.speaker != Speaker.SYSTEM
                    or not state.identity_is_valid(
                        event.timestamp,
                        self.identity_expiry,
                    )
                    or event.metadata.get("authorized")
                    is not True
                    or event.metadata.get("customer_id")
                    != call.customer_id
                ):
                    report(
                        "PRIVACY-001",
                        event,
                        "Unauthorized customer data disclosure.",
                        "Verify identity and authorization "
                        "before releasing personal data.",
                    )

            # ---------------------------------
            # 8. Opt-out and termination
            # ---------------------------------

            elif kind == EventType.OPT_OUT:

                if event.speaker != Speaker.CUSTOMER:
                    report(
                        "CONTACT-001",
                        event,
                        "Invalid opt-out event source.",
                        "Validate the customer opt-out event.",
                    )

                state.opt_out()

            elif kind == EventType.CALL_ENDED:

                if event.speaker != Speaker.SYSTEM:
                    report(
                        "INTEGRITY-001",
                        event,
                        "Untrusted call termination event.",
                        "Use a trusted call-end event.",
                    )

                state.end_call()

        if not state.ended:

            report(
                "INTEGRITY-001",
                call.events[-1],
                "Call ended without a valid termination event.",
                "Obtain the complete event stream.",
            )

        return violations
