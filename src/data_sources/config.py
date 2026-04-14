import os
from dotenv import load_dotenv
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

RIOT_API_KEY    = os.getenv("RIOT_API_KEY", "")
STEAM_API_KEY   = os.getenv("STEAM_API_KEY", "")
API_SPORTS_KEY  = os.getenv("API_SPORTS_KEY", "")
THESPORTSDB_KEY = os.getenv("THESPORTSDB_API_KEY", "1")
BALLDONTLIE_KEY = os.getenv("BALLDONTLIE_API_KEY", "")

TIMEOUT     = int(os.getenv("REQUEST_TIMEOUT", 30))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))
CACHE_TTL   = int(os.getenv("CACHE_TTL_SECONDS", 300))

retry_on_failure = retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)

logger.info("Stratix config loaded.")