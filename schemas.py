"""Request and response schemas for the fraud detection API."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class PredictionRequest(BaseModel):
    """Validate incoming transaction features."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    features: Annotated[
        list[float],
        Field(min_length=4, max_length=4),
    ]

    @field_validator("features", mode="before")
    @classmethod
    def validate_numeric_types(cls, values):
        """Reject strings, booleans and non-numeric values."""

        if not isinstance(values, list):
            raise ValueError("Features must be a list.")

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            for value in values
        ):
            raise ValueError("All features must be numeric.")

        return values

    @field_validator("features")
    @classmethod
    def validate_feature_ranges(cls, values):
        """Validate individual transaction feature ranges."""

        amount, login_time, new_account, risk_score = values

        if amount < 0:
            raise ValueError(
                "Transaction amount cannot be negative."
            )

        if login_time < 0:
            raise ValueError(
                "Time since last login cannot be negative."
            )

        if new_account not in (0, 1):
            raise ValueError(
                "New account status must be 0 or 1."
            )

        if not 0 <= risk_score <= 1:
            raise ValueError(
                "Device risk score must be between 0 and 1."
            )

        return values


class PredictionResponse(BaseModel):
    """Structured successful prediction response."""

    status: Literal["success"] = "success"
    prediction: Literal[0, 1]
    confidence: float = Field(ge=0, le=1)
    label: Literal["Fraudulent", "Non-fraudulent"]


class ErrorResponse(BaseModel):
    """Standardised API error response."""

    status: Literal["error"] = "error"
    message: str


class HealthResponse(BaseModel):
    """Model readiness response."""

    status: Literal["healthy", "unhealthy"]
    model_loaded: bool