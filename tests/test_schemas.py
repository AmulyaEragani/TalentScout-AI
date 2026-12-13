import pytest
from pydantic import ValidationError

from talent_scout.schemas import HiringRequest


def test_hiring_request_normalizes_currency() -> None:
    assert HiringRequest(role="Data Analyst", location="Bangalore", currency="inr").currency == "INR"


def test_role_is_required() -> None:
    with pytest.raises(ValidationError):
        HiringRequest(role="x")
