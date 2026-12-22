"""Request and response models for the API.

FastAPI and Pydantic check each request against these models before our code runs.
If a check fails, the API returns HTTP 422 and names the field and the problem.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Length limits. The message limit covers the longest email in the training data
# (228,369 characters), so no valid training-style email is rejected.
MAX_SUBJECT_CHARS = 1000
MAX_MESSAGE_CHARS = 250000


class EmailIn(BaseModel):
    """The email to classify. Send a subject, a message, or both."""

    # extra="forbid" rejects unknown fields, so a typo such as "body" is reported
    # instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(
        default="",
        max_length=MAX_SUBJECT_CHARS,
        description="Email subject line. May be empty if the message is given.",
        examples=["You have won a prize"],
    )
    message: str = Field(
        default="",
        max_length=MAX_MESSAGE_CHARS,
        description="Email body. May be empty if the subject is given.",
        examples=["Click here to claim your free money now!!!"],
    )

    @model_validator(mode="after")
    def check_not_both_empty(self):
        # Same rule as Phase 2: an email with no subject and no message is not
        # classified. Whitespace-only counts as empty.
        if not self.subject.strip() and not self.message.strip():
            raise ValueError("Provide a subject or a message. Both are empty or only spaces.")
        return self


class PredictionOut(BaseModel):
    """The prediction for one email."""

    prediction: Literal["spam", "ham"] = Field(description="Predicted class: spam or ham (genuine).")
    is_spam: bool = Field(description="True when the prediction is spam.")
    model: str = Field(description="Name of the classifier that made the prediction.")
    execution_time_ms: float = Field(description="Time to build the text and predict, in milliseconds.")


class HealthOut(BaseModel):
    """Whether the API and its model are ready to predict."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    vectorizer_loaded: bool
    model_name: Optional[str] = None
    error: Optional[str] = Field(default=None, description="Why loading failed, if it did.")
