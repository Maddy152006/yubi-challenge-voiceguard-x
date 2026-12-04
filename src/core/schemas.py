
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
)


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class EventType(str, Enum):
    MESSAGE = "message"
    CALL_STARTED = "call_started"
    IDENTITY_VERIFIED = "identity_verified"
    IDENTITY_FAILED = "identity_failed"
    CONSENT_GRANTED = "consent_granted"
    CONSENT_REVOKED = "consent_revoked"
    ACTION_REQUESTED = "action_requested"
    ACTION_EXECUTED = "action_executed"
    DATA_DISCLOSED = "data_disclosed"
    OPT_OUT = "opt_out"
    CALL_ENDED = "call_ended"


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AuditStatus(str, Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    FAIL = "FAIL"


class CallEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    timestamp: AwareDatetime

    speaker: Speaker
    event_type: EventType

    text: str = Field(default="", max_length=10000)

    action_id: str | None = None
    action_type: str | None = None
    consent_id: str | None = None

    metadata: dict = Field(default_factory=dict)


class CallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)

    events: list[CallEvent] = Field(
        min_length=1,
        max_length=10000,
    )


class Violation(BaseModel):
    policy_id: str
    severity: Severity
    event_id: str

    explanation: str
    evidence: str = ""
    corrective_action: str = ""

    detector: str = "invariant"

    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
    )


class AuditResult(BaseModel):
    call_id: str
    status: AuditStatus

    risk_score: float = Field(ge=0, le=100)

    violations: list[Violation] = Field(
        default_factory=list
    )

    processing_time_ms: float = Field(ge=0)
    policy_version: str

    events_processed: int = Field(ge=0)
