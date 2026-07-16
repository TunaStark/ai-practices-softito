"""Part A — structured extraction with a self-healing validation loop.

Turns 6 messy support emails into typed records. The lesson: an LLM's free text
becomes a *software contract* only when it is validated against a schema. We use
pydantic as the contract and retry once with the error message on failure — the
"self-healing" pattern that makes LLM extraction production-usable.
"""

from __future__ import annotations

import json
from enum import Enum

from pydantic import BaseModel, Field, ValidationError

from llm import chat


# ---------------------------------------------------------------------------
# The contract. issue_type is an enum so the model cannot invent categories.
# ---------------------------------------------------------------------------
class IssueType(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    DELIVERY = "delivery"
    ACCOUNT = "account"
    OTHER = "other"


class SupportTicket(BaseModel):
    customer_name: str = Field(description="full name of the customer")
    product: str = Field(description="the product or service mentioned")
    issue_type: IssueType = Field(description="the category of the problem")
    urgency: int = Field(ge=1, le=5, description="1 = trivial, 5 = critical")
    summary: str = Field(description="one-sentence summary of the issue")


# Six messy, realistic emails (Turkish-flavoured names). Deliberately informal:
# typos, run-on sentences, missing punctuation — the mess extraction must survive.
EMAILS: list[str] = [
    "hi my name is Mehmet Yilmaz i bought the AtlasPro router last week and it keeps "
    "dropping wifi every 10 mins its unusable please help ASAP im working from home!!!",

    "Hello, this is Ayşe Kaya. I was charged twice for my Premium subscription this "
    "month (49.90 each). Could you refund the duplicate charge? Not urgent but annoying.",

    "yo the delivery for my SmartKettle never showed up, tracking says delivered but "
    "nothing here. been 5 days. -Can Demir",

    "Dear support team, Elif Şahin here. I cannot log into my account, it says password "
    "incorrect but I just reset it. I have an important report due, this is critical.",

    "merhaba, Burak Öztürk. the ZenBook laptop screen has a dead pixel line down the "
    "middle. still works but looks bad, would like a replacement when possible.",

    "Hi, Deniz Arslan writing. Just wanted to say the new AtlasPro firmware fixed my "
    "earlier issue, but now the mobile app won't pair. minor thing, no rush.",
]


def _build_messages(email: str, error: str | None = None) -> list[dict[str, str]]:
    schema = json.dumps(SupportTicket.model_json_schema(), indent=2)
    system = (
        "You extract structured support tickets from raw customer emails. "
        "Respond with ONLY a JSON object matching this schema:\n" + schema
    )
    user = f"Email:\n{email}"
    if error:
        # Self-healing: feed the validation error back so the model can fix itself.
        user += f"\n\nYour previous attempt failed validation:\n{error}\nFix it."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_ticket(email: str) -> SupportTicket | None:
    """Extract + validate, retrying once on ValidationError. None if both fail."""
    error: str | None = None
    for _attempt in range(2):  # first pass, then one self-healing retry
        raw = chat(_build_messages(email, error), json_mode=True)
        try:
            return SupportTicket.model_validate_json(_strip_fences(raw))
        except (ValidationError, ValueError) as exc:
            error = str(exc)  # fed back into the next attempt
    return None


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()
