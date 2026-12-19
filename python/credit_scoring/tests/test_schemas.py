import pytest
from pydantic import ValidationError

from src.server.schemas import CreditRiskInput


@pytest.fixture
def valid_client() -> dict:
    return {
        "Age": 35,
        "Sex": "male",
        "Job": 2,
        "Housing": "own",
        "Saving accounts": "moderate",
        "Checking account": "little",
        "Credit amount": 2500,
        "Duration": 12,
        "Purpose": "car",
    }


def test_valid_client_parses_with_aliases(valid_client):
    obj = CreditRiskInput.model_validate(valid_client)
    dumped = obj.model_dump(mode="json", by_alias=True)

    assert dumped["Age"] == 35
    assert dumped["Credit amount"] == 2500.0
    assert dumped["Saving accounts"] == "moderate"
    assert dumped["Checking account"] == "little"


@pytest.mark.parametrize("raw_val", ["None", "NA", "", "null", None])
def test_null_strings_normalized_to_none(valid_client, raw_val):
    payload = {**valid_client, "Checking account": raw_val}
    obj = CreditRiskInput.model_validate(payload)

    assert obj.Checking_account is None


@pytest.mark.parametrize("bad_age", [-5, 0, 17, 150])
def test_invalid_age_rejected(valid_client, bad_age):
    payload = {**valid_client, "Age": bad_age}
    with pytest.raises(ValidationError):
        CreditRiskInput.model_validate(payload)


def test_invalid_category_rejected(valid_client):
    payload = {**valid_client, "Checking account": "inventado"}
    with pytest.raises(ValidationError):
        CreditRiskInput.model_validate(payload)


def test_missing_required_field_rejected(valid_client):
    payload = dict(valid_client)
    del payload["Credit amount"]
    with pytest.raises(ValidationError):
        CreditRiskInput.model_validate(payload)
