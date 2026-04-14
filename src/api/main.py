import sys
sys.path.insert(0, '.')
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from src.api.routes import players, games, analysis
from src.api.routes import recap

app = FastAPI(
    title="Stratix API",
    description="Sports analytics API powered by AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(players.router, prefix="/players", tags=["Players"])
app.include_router(games.router,   prefix="/games",   tags=["Games"])
app.include_router(analysis.router, prefix="/analysis", tags=["Analysis"])
app.include_router(recap.router,   prefix="/recap",   tags=["Recap"])

@app.get("/")
def root():
    return {"status": "ok", "service": "Stratix API", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "healthy"}

logger.info("Stratix API initialized")