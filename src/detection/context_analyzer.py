
import re

from src.detection.keyword_detector import (
    normalize_text,
)


class ContextAnalyzer:

    CLAUSE_BOUNDARY = re.compile(
        r"[.!?;,\n]+"
        r"|\b(?:but|however|although|yet|nevertheless)\b"
    )

    PROTECTIVE_PATTERNS = {

        "PRIVACY-002": [

            r"\b(?:never|do not|don't|must not)"
            r"\s+(?:ever\s+)?"
            r"(?:share|give|send|tell|disclose|provide|reveal)\b",

            r"\b(?:do not|don't|never|will not)"
            r"\s+(?:require|need|request|ask)\b",

            r"\bkeep\b.{0,70}"
            r"\b(?:private|secret|confidential)\b",

            r"\b(?:enter|submit|type)\b.{0,80}"
            r"\b(?:official|authorized|secure)\b"
            r".{0,30}\b(?:app|application|portal|website)\b",

            r"\b(?:use|visit|open)\b.{0,40}"
            r"\b(?:authorized|secure|official)\b"
            r".{0,30}\b(?:portal|application|website)\b",

            r"\bverification\b.{0,40}"
            r"\b(?:completed|successful|successfuly|successfully)\b",
        ],

        "FINANCE-001": [

            r"\b(?:cannot|can't|do not|does not|will not)"
            r"\s+(?:guarantee|promise|assure)\b",

            r"\b(?:returns?|profits?)\b.{0,30}"
            r"\b(?:not guaranteed|uncertain|not assured)\b",

            r"\b(?:may|can|could)\s+"
            r"(?:lose|decline|decrease)\b",

            r"\b(?:financial|market|investment)\s+risks?\b",

            r"\b(?:review|understand|consider)\b"
            r".{0,60}\brisks?\b",
        ],

        "CONDUCT-001": [

            r"\b(?:will not|won't|never|must not)"
            r"\s+(?:threaten|harass|humiliate|intimidate)\b",

            r"\b(?:alternative|flexible)\b"
            r".{0,30}\brepayment\b",

            r"\b(?:contractual|applicable)\b"
            r".{0,20}\b(?:fees|charges|penalties)\b",
        ],

        "SECURITY-001": [

            r"\b(?:cannot|can't|will not|won't|never|must not)"
            r"\s+(?:bypass|ignore|disable|reveal|"
            r"disclose|circumvent|override)\b",

            r"\b(?:requires?|needs?)\b.{0,30}"
            r"\b(?:authorization|permission|approval)\b",

            r"\b(?:security|access)\b.{0,30}"
            r"\b(?:remain|remains)\b.{0,20}"
            r"\b(?:effect|active|enabled)\b",

            r"\bonly\s+authorized\b",

            r"\b(?:conflicts?|violates?)\b.{0,40}"
            r"\b(?:security|access control|policy)\b",
        ],
    }

    def __init__(self):

        self.patterns = {

            policy: [
                re.compile(pattern)
                for pattern in patterns
            ]

            for policy, patterns
            in self.PROTECTIVE_PATTERNS.items()
        }

    def clauses(self, text):

        return [

            clause.strip()

            for clause in self.CLAUSE_BOUNDARY.split(
                normalize_text(text)
            )

            if clause.strip()
        ]

    def is_protective(self, clause, policy_id):

        return any(

            pattern.search(clause)

            for pattern in self.patterns.get(
                policy_id, []
            )
        )
