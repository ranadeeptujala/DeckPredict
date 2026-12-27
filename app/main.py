from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.card_bundle import card_bundle
from app.project import API_VERSION, PROJECT_DESCRIPTION, PROJECT_NAME
from app.next_card import uniform_next
from app.next_card_bundle import next_card_bundle
from app.schemas import (
    CardPredictRequest,
    CardPredictResponse,
    HealthResponse,
    NextCardRequest,
    NextCardResponse,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        card_bundle.load()
    except FileNotFoundError:
        pass
    try:
        next_card_bundle.load()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title=PROJECT_NAME,
    description=PROJECT_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        card_model_loaded=card_bundle.model is not None,
        next_card_model_loaded=next_card_bundle.model is not None,
    )


@app.post(
    "/predict/card",
    response_model=CardPredictResponse,
    summary="Identify a card from rank and suit",
)
def predict_card(body: CardPredictRequest) -> CardPredictResponse:
    if card_bundle.model is None:
        raise HTTPException(
            status_code=503,
            detail="Card model not loaded. Run: python train_cards.py",
        )
    try:
        pred, label, prob_map = card_bundle.predict(body.rank, body.suit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    top = dict(sorted(prob_map.items(), key=lambda x: -x[1])[:5])
    return CardPredictResponse(
        predicted_class=pred,
        predicted_card=label,
        rank=body.rank,
        suit=body.suit.lower(),
        top_probabilities=top,
    )


@app.post(
    "/predict/card/next",
    response_model=NextCardResponse,
    summary="Guess next card given cards already dealt (fun demo)",
)
def predict_next_card(body: NextCardRequest) -> NextCardResponse:
    try:
        if next_card_bundle.model is not None:
            label, top, n_rem = next_card_bundle.predict(body.history)
            return NextCardResponse(
                predicted_next_card=label,
                remaining_in_deck=n_rem,
                top_probabilities=top,
                mode="model",
            )
        label, top, n_rem = uniform_next(body.history)
        return NextCardResponse(
            predicted_next_card=label,
            remaining_in_deck=n_rem,
            top_probabilities=top,
            mode="uniform",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/meta/cards")
def meta_cards() -> dict:
    if card_bundle.meta is None:
        raise HTTPException(status_code=503, detail="Card model not loaded")
    return card_bundle.meta


@app.get("/meta/cards/next")
def meta_next_card() -> dict:
    if next_card_bundle.meta is None:
        raise HTTPException(status_code=503, detail="Next-card model not loaded")
    return next_card_bundle.meta