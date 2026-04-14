import os
from google import genai
from google.genai import types
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


class GeminiClient:
    """Fallback LLM — Gemini Flash 2.0 (free tier)"""

    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", ""))
        self.model = "gemini-2.0-flash"
        logger.info("GeminiClient initialized — model: gemini-2.0-flash")

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        result = response.text
        logger.debug(f"Gemini response: {result[:100]}...")
        return result

    def analyze_game(self, game_data: dict) -> str:
        return self.chat(f"Analyze this sports game data and provide insights:\n{game_data}")

    def summarize_player(self, player_stats: dict) -> str:
        return self.chat(f"Summarize this player's performance based on stats:\n{player_stats}")


class LLMRouter:
    """Routes requests to Groq first, falls back to Gemini"""

    def __init__(self):
        from .groq_client import GroqClient
        self.primary  = GroqClient()
        self.fallback = GeminiClient()
        logger.info("LLMRouter initialized — primary: Groq, fallback: Gemini")

    def chat(self, prompt: str, **kwargs) -> str:
        try:
            return self.primary.chat(prompt, **kwargs)
        except Exception as e:
            logger.warning(f"Groq failed: {e} — switching to Gemini")
            return self.fallback.chat(prompt, **kwargs)