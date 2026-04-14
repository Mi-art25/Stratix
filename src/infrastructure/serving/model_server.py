import os
import torch
import ollama
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


class HFModelServer:
    """Model serving via HuggingFace Spaces (free tier)"""

    def __init__(self, endpoint_url: str = ""):
        self.endpoint_url = endpoint_url or os.getenv("HF_ENDPOINT_URL", "")
        logger.info(f"HFModelServer initialized — endpoint: {self.endpoint_url}")

    def predict(self, payload: dict) -> dict:
        import httpx
        headers = {"Authorization": f"Bearer {os.getenv('HF_TOKEN', '')}"}
        r = httpx.post(self.endpoint_url, json=payload, headers=headers, timeout=30)
        r.raise_for_status()
        return r.json()


class OllamaServer:
    """Self-hosted model serving via Ollama + DeepSeek"""

    def __init__(self, model: str = "deepseek-r1"):
        self.model = model
        logger.info(f"OllamaServer initialized — model: {model}")

    def chat(self, prompt: str) -> str:
        try:
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            result = response["message"]["content"]
            logger.debug(f"Ollama response: {result[:100]}...")
            return result
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            raise

    def is_available(self) -> bool:
        try:
            ollama.list()
            return True
        except Exception:
            return False


class ModelRouter:
    """Routes to HF Spaces or Ollama depending on availability"""

    def __init__(self):
        self.hf     = HFModelServer()
        self.ollama = OllamaServer()
        logger.info("ModelRouter initialized")

    def predict(self, prompt: str) -> str:
        if self.ollama.is_available():
            logger.info("Routing to Ollama")
            return self.ollama.chat(prompt)
        logger.info("Routing to HuggingFace Spaces")
        return self.hf.predict({"inputs": prompt})