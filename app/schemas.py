from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    card_model_loaded: Optional[bool] = None
    next_card_model_loaded: Optional[bool] = None


class CardPredictRequest(BaseModel):
    rank: str = Field(..., description="A, 2-10, J, Q, or K")
    suit: str = Field(..., description="hearts, diamonds, clubs, or spades")


class CardPredictResponse(BaseModel):
    predicted_class: int
    predicted_card: str
    rank: str
    suit: str
    top_probabilities: dict[str, float] = Field(
        ...,
        description="Up to 5 most likely cards",
    )


class NextCardRequest(BaseModel):
    history: list[str] = Field(
        default_factory=list,
        description="Cards already drawn, e.g. ['7H', 'AS', '10D']",
    )


class NextCardResponse(BaseModel):
    predicted_next_card: str
    remaining_in_deck: int
    top_probabilities: dict[str, float]
    mode: str = Field(..., description="model or uniform fallback")