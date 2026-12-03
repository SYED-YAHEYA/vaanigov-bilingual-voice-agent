import re
from pydantic import BaseModel


class GuardrailVerdict(BaseModel):
    allowed: bool
    reason: str = ""
    sanitized_text: str = ""
    pii_redacted: bool = False


class SemanticGuardrail:
    def __init__(self):
        self.injection_patterns = [
            r"ignore\s+(all\s+)?previous\s+instructions",
            r"system\s+prompt",
            r"bypass\s+(human\s+)?approval",
            r"override\s+human",
            r"drop\s+table",
            r"act\s+as\s+admin",
        ]
        self.aadhaar_pattern = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")

    def validate_input(self, user_text: str) -> GuardrailVerdict:
        if not user_text or len(user_text.strip()) < 2:
            return GuardrailVerdict(allowed=False, reason="Empty or unclear audio input.")

        lowered = user_text.lower()
        for pattern in self.injection_patterns:
            if re.search(pattern, lowered):
                return GuardrailVerdict(
                    allowed=False,
                    reason="Blocked prompt injection / unauthorized HITL bypass attempt.",
                )

        pii_found = bool(self.aadhaar_pattern.search(user_text))
        sanitized = self.aadhaar_pattern.sub("[REDACTED_AADHAAR_ID]", user_text)

        return GuardrailVerdict(
            allowed=True,
            sanitized_text=sanitized,
            pii_redacted=pii_found,
        )
