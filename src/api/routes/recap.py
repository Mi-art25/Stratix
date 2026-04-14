"""
src/api/routes/recap.py
POST /recap/generate  — generate AI recap for a match
GET  /recap/{match_id} — fetch cached recap
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from loguru import logger
from src.ai.recap import generate_recap

router = APIRouter()


class TopPerformer(BaseModel):
    name: str
    stats: str


class KeyEvent(BaseModel):
    time: Optional[str] = None
    description: str


class RecapRequest(BaseModel):
    match_id: str
    sport: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    date: Optional[str] = "recently"
    top_performers: Optional[List[TopPerformer]] = []
    key_events: Optional[List[KeyEvent]] = []


recap_cache: dict = {}


@router.post("/generate")
async def generate_match_recap(req: RecapRequest):
    if req.match_id in recap_cache:
        logger.info(f"Returning cached recap for {req.match_id}")
        return recap_cache[req.match_id]

    try:
        result = await generate_recap(req.model_dump())
        recap_cache[req.match_id] = result
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/{match_id}")
async def get_recap(match_id: str):
    if match_id not in recap_cache:
        raise HTTPException(status_code=404, detail="Recap not found. Generate it first.")
    return recap_cache[match_id]


@router.get("/demo/nba")
async def demo_nba_recap():
    """Demo endpoint — generates a sample NBA recap."""
    demo_match = {
        "match_id": "demo-nba-001",
        "sport": "NBA Basketball",
        "home_team": "Los Angeles Lakers",
        "away_team": "Golden State Warriors",
        "home_score": 118,
        "away_score": 112,
        "date": "April 13, 2026",
        "top_performers": [
            {"name": "LeBron James", "stats": "34 pts, 9 reb, 8 ast"},
            {"name": "Stephen Curry", "stats": "31 pts, 6 ast, 5 threes"},
            {"name": "Anthony Davis", "stats": "22 pts, 14 reb, 3 blk"},
        ],
        "key_events": [
            {"time": "Q3 8:42", "description": "Lakers go on 12-0 run to flip a 6-point deficit"},
            {"time": "Q4 2:15", "description": "LeBron hits go-ahead mid-range jumper"},
            {"time": "Q4 0:08", "description": "Curry three-pointer rattles out at the buzzer"},
        ],
    }
    return await generate_recap(demo_match)


@router.get("/demo/esports")
async def demo_esports_recap():
    """Demo endpoint — generates a sample esports recap."""
    demo_match = {
        "match_id": "demo-val-001",
        "sport": "Valorant",
        "home_team": "Team Liquid",
        "away_team": "Cloud9",
        "home_score": 13,
        "away_score": 9,
        "date": "April 13, 2026",
        "top_performers": [
            {"name": "ScreaM", "stats": "28 kills, 0.72 KAST, 312 ACS"},
            {"name": "Leaf", "stats": "24 kills, 4 aces, 289 ACS"},
        ],
        "key_events": [
            {"time": "Round 12", "description": "ScreaM clutches a 1v3 on Bind A-site to close the half"},
            {"time": "Round 19", "description": "Team Liquid executes a perfect 5-man rush on B-site"},
            {"time": "Round 22", "description": "Cloud9 eco round steal extends the match"},
        ],
    }
    return await generate_recap(demo_match)