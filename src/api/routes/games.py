from fastapi import APIRouter, HTTPException
from loguru import logger

router = APIRouter()


@router.get("/")
def get_games(season: int = 2024, limit: int = 10):
    try:
        from src.data_sources.scrapers import NBAStatsScraper
        scraper = NBAStatsScraper()
        df = scraper.get_game_log(season=f"{season-1}-{str(season)[2:]}")
        games = df.head(limit).to_dict(orient="records")
        return {"games": games, "count": len(games)}
    except Exception as e:
        logger.error(f"Error fetching games: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{game_id}")
def get_game(game_id: str):
    try:
        return {"game_id": game_id, "status": "Game details endpoint ready"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{game_id}/analysis")
def get_game_analysis(game_id: str):
    try:
        from src.ai.llm.groq_client import GroqClient
        llm = GroqClient()
        analysis = llm.analyze_game({"game_id": game_id})
        return {"game_id": game_id, "analysis": analysis}
    except Exception as e:
        logger.error(f"Error analyzing game: {e}")
        raise HTTPException(status_code=500, detail=str(e))