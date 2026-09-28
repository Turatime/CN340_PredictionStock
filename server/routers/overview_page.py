from fastapi import APIRouter

from server.schemas import OverviewPage, Ticker
from server.service import decision, prediction, price

router = APIRouter(prefix='/api/pages', tags=['pages'])


@router.get('/overview', response_model=OverviewPage)
def overview(ticker: Ticker = 'ADVANC'):
    return OverviewPage(
        ticker=ticker,
        latest_price=price.latest_price(ticker),
        previous_close=price.previous_close(ticker),
        predictions=prediction.latest_by_task(ticker),
        task4_position=decision.current_position(ticker),
        latest_job=None,
    )
