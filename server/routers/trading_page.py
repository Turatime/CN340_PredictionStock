from fastapi import APIRouter

from server.schemas import SystemPage, Ticker

router = APIRouter(prefix='/api/pages', tags=['pages'])


@router.get('/system', response_model=SystemPage)
def system(ticker: Ticker = 'ADVANC'):
    return SystemPage(ticker=ticker, job_runs=[], model_runs=[])
