from fastapi import APIRouter, HTTPException
from loguru import logger

router = APIRouter()


@router.get("/")
def get_players(search: str = "", limit: int = 25):
    try:
        from src.data_sources.scrapers import NBAStatsScraper
        scraper = NBAStatsScraper()
        players = scraper.find_player(search)[:limit]
        return {"players": players, "count": len(players)}
    except Exception as e:
        logger.error(f"Error fetching players: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{player_id}/career")
def get_player_career(player_id: int):
    try:
        from src.data_sources.scrapers import NBAStatsScraper
        scraper = NBAStatsScraper()
        df = scraper.get_player_career(player_id) if hasattr(scraper, 'get_player_career') else []
        return {"player_id": player_id, "career_stats": df if isinstance(df, list) else df.to_dict(orient="records")}
    except Exception as e:
        logger.error(f"Error fetching career stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{player_id}/summary")
def get_player_summary(player_id: int):
    try:
        from src.ai.llm.groq_client import GroqClient
        llm = GroqClient()
        summary = llm.summarize_player({"player_id": player_id})
        return {"player_id": player_id, "summary": summary}
    except Exception as e:
        logger.error(f"Error generating summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))