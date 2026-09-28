from fastapi import APIRouter

from server.schemas import PredictionsPage, Ticker
from server.service import prediction

router = APIRouter(prefix='/api/pages', tags=['pages'])


@router.get('/predictions', response_model=PredictionsPage)
def predictions(ticker: Ticker = 'ADVANC'):
    return PredictionsPage(
        ticker=ticker,
        rows=prediction.history(ticker),
        metrics=prediction.metrics(ticker),
    )
