from fastapi import APIRouter
from server import demo_data
from server.schemas import SystemPage, Ticker
router = APIRouter(prefix='/api/pages', tags=['pages'])

@router.get('/system', response_model=SystemPage)
def system(ticker: Ticker = 'ADVANC'):
    return SystemPage(ticker=ticker, job_runs=sorted(demo_data.JOB_RUNS, key=lambda r: r['started_at'], reverse=True),
        model_runs=sorted(demo_data.MODEL_RUNS, key=lambda r: r['model_version'], reverse=True))
