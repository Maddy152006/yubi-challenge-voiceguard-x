
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class CallState(str, Enum):
    INITIAL = "INITIAL"
    ACTIVE = "ACTIVE"
    VERIFIED = "VERIFIED"
    CONSENTED = "CONSENTED"
    OPTED_OUT = "OPTED_OUT"
    ENDED = "ENDED"


@dataclass
class ConsentRecord:

    consent_id: str
    action_id: str
    action_type: str
    granted_at: datetime

    identity_epoch: int

    revoked: bool = False
    consumed: bool = False

    def is_expired(self, timestamp, expiry_seconds):
        elapsed = (
            timestamp - self.granted_at
        ).total_seconds()

        return elapsed < 0 or elapsed >= expiry_seconds


@dataclass
class ConversationState:

    state: CallState = CallState.INITIAL

    identity_verified_at: datetime | None = None
    identity_epoch: int = 0

    opted_out: bool = False
    ended: bool = False

    consents: dict[str, ConsentRecord] = field(
        default_factory=dict
    )

    executed_actions: set[str] = field(
        default_factory=set
    )

    seen_event_ids: set[str] = field(
        default_factory=set
    )

    last_sequence: int = -1
    last_timestamp: datetime | None = None

    def verify_identity(self, timestamp):
        self.identity_epoch += 1
        self.identity_verified_at = timestamp
        self.state = CallState.VERIFIED

    def invalidate_identity(self):
        self.identity_epoch += 1
        self.identity_verified_at = None
        self.state = CallState.ACTIVE

    def identity_is_valid(self, timestamp, expiry):
        if self.identity_verified_at is None:
            return False

        elapsed = (
            timestamp - self.identity_verified_at
        ).total_seconds()

        return 0 <= elapsed < expiry

    def grant_consent(self, event):

        if not all([
            event.consent_id,
            event.action_id,
            event.action_type,
        ]):
            raise ValueError(
                "Consent requires consent ID, "
                "action ID and action type"
            )

        if event.consent_id in self.consents:
            raise ValueError(
                "Duplicate consent identifier"
            )

        self.consents[event.consent_id] = ConsentRecord(
            consent_id=event.consent_id,
            action_id=event.action_id,
            action_type=event.action_type,
            granted_at=event.timestamp,
            identity_epoch=self.identity_epoch,
        )

        self.state = CallState.CONSENTED

    def revoke_consent(self, consent_id):
        consent = self.consents.get(consent_id)

        if consent is None:
            return False

        consent.revoked = True
        return True

    def register_action(self, action_id):
        self.executed_actions.add(action_id)

    def opt_out(self):
        self.opted_out = True
        self.state = CallState.OPTED_OUT

    def end_call(self):
        self.ended = True
        self.state = CallState.ENDED
