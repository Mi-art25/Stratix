import os
from groq import Groq
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


class GroqClient:
    """Primary LLM — Groq (Llama 3.3 70B, free 1M tokens/day)"""

    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
        self.model = "llama-3.3-70b-versatile"
        logger.info(f"GroqClient initialized — model: {self.model}")

    def chat(self, prompt: str, system: str = "You are a sports analytics AI.", max_tokens: int = 1024) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
        )
        result = response.choices[0].message.content
        logger.debug(f"Groq response: {result[:100]}...")
        return result

    def analyze_game(self, game_data: dict) -> str:
        prompt = f"Analyze this sports game data and provide insights:\n{game_data}"
        return self.chat(prompt)

    def summarize_player(self, player_stats: dict) -> str:
        prompt = f"Summarize this player's performance based on stats:\n{player_stats}"
        return self.chat(prompt)