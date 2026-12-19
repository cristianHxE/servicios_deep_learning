from enum import Enum
from typing import Optional, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

class SexEnum(str, Enum):
    male = "male"
    female = "female"

class HousingEnum(str, Enum):
    own = "own"
    rent = "rent"
    free = "free"


class SavingAccountsEnum(str, Enum):
    little = "little"
    moderate = "moderate"
    quite_rich = "quite rich"
    rich = "rich"


class CheckingAccountEnum(str, Enum):
    little = "little"
    moderate = "moderate"
    rich = "rich"
class PurposeEnum(str, Enum):
    car = "car"
    furniture_equipment = "furniture/equipment"
    radio_tv = "radio/TV"
    domestic_appliances = "domestic appliances"
    repairs = "repairs"
    education = "education"
    business = "business"
    vacation_others = "vacation/others"

class CreditRiskInput(BaseModel):
    """Entrada de un solicitante de crédito"""
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example":{
                "Age":25,
                "Sex":"male",
                "Job":2,
                "Housing": "own",
                "Saving accounts": "moderate",
                "Checking account": None,
                "Credit amount": 2500,
                "Duration": 12,
                "Purpose": "car",

            }
        },
    )

    Age: int = Field(..., ge=18,le=120, description="Edad del solicitante en años.")
    Sex: SexEnum
    Job: int = Field(...,ge=0,le=3, description="Nivel de habilidad laboral (0 a 3).")
    Housing: HousingEnum
    Saving_accounts: Optional[SavingAccountsEnum] = Field(
        default=None, alias="Saving accounts"
        )
    Checking_account: Optional[CheckingAccountEnum] = Field(
        default=None, alias="Checking account"
    )
    Credit_amount: float = Field(..., gt=0, alias="Credit amount")
    Duration: int = Field(..., ge=1, description="Duración del crédito en meses.")
    Purpose: PurposeEnum 

    @field_validator("Saving_accounts","Checking_account",mode="before")
    @classmethod

    def normalize_null_strings(cls,value:Any)  -> Any:

        """Convierte textos como 'None', 'NA' o '' en None real."""
        if isinstance(value,str) and value.strip().lower() in {
            "",
            "none",
            "na",
            "null",
            "nan"
        }:
            return None
        return value

class CreditRiskOutput(BaseModel):
    """Formato de salida de la prediccion (0=bad, 1=good)"""
    prob_good: float = Field(..., ge=0.0,le=1.0)
    prob_bad: float = Field(...,ge=0.0, le=1.0)
    risk_code: Literal[0,1]
    risk_label: Literal["bad","good"]
    threshold: float =Field(..., gt=0.0,lt=1.0)

