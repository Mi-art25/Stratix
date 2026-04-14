from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger
from typing import Optional

router = APIRouter()


class AnalysisRequest(BaseModel):
    prompt: str
    context: dict = {}


class PlayerPositionRequest(BaseModel):
    track_id: int
    positions: list[list[float]]


class DraftRequest(BaseModel):
    game: str               # "lol" or "valorant"
    team:  list[str]        # your team's picks
    enemy: list[str] = []   # enemy picks (optional)


class MetaTrendRequest(BaseModel):
    puuid: str
    count: Optional[int] = 20


@router.post("/ask")
def ask_ai(request: AnalysisRequest):
    try:
        from src.ai.llm.gemini_client import LLMRouter
        llm = LLMRouter()
        response = llm.chat(
            f"Context: {request.context}\n\nQuestion: {request.prompt}"
        )
        return {"response": response}
    except Exception as e:
        logger.error(f"Error in AI analysis: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict-movement")
def predict_movement(request: PlayerPositionRequest):
    try:
        import torch
        import numpy as np
        from src.ai.models.sequence import PlayerSequenceModel, SequenceTrainer

        model   = PlayerSequenceModel()
        trainer = SequenceTrainer(model)
        seq     = np.array(request.positions, dtype=np.float32)
        pred    = trainer.predict(seq)
        return {
            "track_id": request.track_id,
            "predicted_next_position": pred.tolist(),
        }
    except Exception as e:
        logger.error(f"Error predicting movement: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict-stats")
def predict_stats(request: dict):
    try:
        from src.ai.models.sequence import PlayerStatsPredictor

        history = request.get("history", [])
        if len(history) < 3:
            raise HTTPException(status_code=400, detail="Need at least 3 games of history")

        predictor   = PlayerStatsPredictor()
        predictions = predictor.predict_with_confidence(history)
        return {"predictions": predictions, "games_used": len(history)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error predicting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/draft")
def analyze_draft(request: DraftRequest):
    """
    Analyze a LoL or Valorant draft.
    Returns win rate estimate, composition tags, counter-picks, and meta picks.
    """
    try:
        if request.game not in ("lol", "valorant"):
            raise HTTPException(status_code=400, detail="game must be 'lol' or 'valorant'")
        if not request.team:
            raise HTTPException(status_code=400, detail="team picks cannot be empty")

        from src.data_sources.esports import DraftAnalyzer
        analyzer = DraftAnalyzer()
        result   = analyzer.analyze_composition(request.game, request.team, request.enemy)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing draft: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/draft/meta")
def get_meta(game: str = "lol"):
    """Return current meta tier list for lol or valorant."""
    try:
        if game not in ("lol", "valorant"):
            raise HTTPException(status_code=400, detail="game must be 'lol' or 'valorant'")
        from src.data_sources.esports import DraftAnalyzer
        analyzer = DraftAnalyzer()
        return {"game": game, "meta": analyzer.get_meta_tiers(game)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching meta: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/draft/counters")
def get_counters(request: DraftRequest):
    """Return counter-pick suggestions for the given picks."""
    try:
        if request.game not in ("lol", "valorant"):
            raise HTTPException(status_code=400, detail="game must be 'lol' or 'valorant'")
        from src.data_sources.esports import DraftAnalyzer
        analyzer = DraftAnalyzer()
        return {"counters": analyzer.get_counter_picks(request.game, request.team)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching counters: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/draft/meta-trends")
def get_live_meta(request: MetaTrendRequest):
    """Fetch live meta trends from recent match history via Riot API."""
    try:
        from src.data_sources.esports import DraftAnalyzer
        analyzer = DraftAnalyzer()
        return analyzer.get_live_meta(request.puuid, request.count)
    except Exception as e:
        logger.error(f"Error fetching live meta: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
def analysis_health():
    return {"status": "Analysis service ready"}