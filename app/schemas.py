"""Request and response formats."""

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Status = Annotated[int, Field(ge=-2, le=9)]
Bill = Annotated[float, Field(ge=-10_000_000, le=10_000_000, allow_inf_nan=False)]
Payment = Annotated[float, Field(ge=0, le=10_000_000, allow_inf_nan=False)]

EXAMPLE = {
    "limit_bal": 50000,
    "repay_status": [2, 2, 0, 0, 0, 0],
    "bill_amt": [48000, 47200, 45100, 43900, 42000, 40500],
    "pay_amt": [0, 1500, 1800, 1700, 1600, 1500],
}


class Customer(BaseModel):
    """
    One card holder, amounts in NT dollars. Lists have six months, latest month first.

    Unknown fields are refused. Sending sex, age, education or marital status therefore gives 422: the model does not
    use them and the service should not receive them.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    limit_bal: float = Field(gt=0, le=100_000_000, allow_inf_nan=False, description="Credit limit")
    repay_status: list[Status] = Field(
        min_length=6, max_length=6,
        description="1 to 9 = months late; 0, -1, -2 = not late (-1 is paid duly, the source does not document 0 and -2)")
    bill_amt: list[Bill] = Field(min_length=6, max_length=6, description="Bill of each month; negative means credit")
    pay_amt: list[Payment] = Field(min_length=6, max_length=6, description="Amount paid in each month")

    def to_row(self) -> list[float]:
        """Values in the order of credit.features.RAW_COLUMNS."""
        return [self.limit_bal, *self.repay_status, *self.bill_amt, *self.pay_amt]


class Batch(BaseModel):
    """Up to 1,000 card holders."""

    model_config = ConfigDict(extra="forbid")

    customers: list[Customer] = Field(min_length=1, max_length=1000)

    def to_rows(self) -> np.ndarray:
        """Matrix of raw values."""
        return np.array([c.to_row() for c in self.customers], dtype=float)


class Prediction(BaseModel):
    """Answer for one card holder."""

    model_config = ConfigDict(protected_namespaces=())

    probability: float = Field(ge=0, le=1, description="Estimated probability of default next month")
    decision: Literal["review", "no_review"] = Field(description="review = send to a credit officer, not a refusal")
    threshold: float = Field(description="Probability from which a review is advised")
    model_version: str


class BatchPrediction(BaseModel):
    """Answers in the order of the request."""

    predictions: list[Prediction]


class Reason(BaseModel):
    """Contribution of one group of inputs."""

    name: str
    contribution: float = Field(description="Log-odds; positive raises the risk")


class Explanation(Prediction):
    """Prediction with the contribution of every group of inputs."""

    base_value: float = Field(description="Log-odds before looking at this customer")
    reasons: list[Reason] = Field(description="Largest effect first. base_value + all contributions = log-odds of probability")


class Health(BaseModel):
    """State of the service."""

    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ready", "no_model"]
    model_version: str | None
