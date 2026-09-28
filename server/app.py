from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from server.routers import overview_page, predictions_page, trading_page, system_page

app = FastAPI(title='CN340 API', description='Data source pending; no Supabase connection')
for module in (overview_page, predictions_page, trading_page, system_page):
    app.include_router(module.router)

WEB_DIR = Path(__file__).resolve().parents[1] / 'web'
if WEB_DIR.is_dir():
    app.mount('/', StaticFiles(directory=str(WEB_DIR), html=True), name='web')
