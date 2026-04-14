import requests
from loguru import logger
from .config import API_SPORTS_KEY, THESPORTSDB_KEY, BALLDONTLIE_KEY, TIMEOUT, retry_on_failure

class APISportsClient:
    BASE_URL = "https://v1.basketball.api-sports.io"

    def __init__(self):
        self.headers = {"x-apisports-key": API_SPORTS_KEY}
        logger.info("APISportsClient ready")

    @retry_on_failure
    def get_games(self, league, season):
        r = requests.get(f"{self.BASE_URL}/games", headers=self.headers,
                         params={"league": league, "season": season}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

class TheSportsDBClient:
    BASE_URL = "https://www.thesportsdb.com/api/v1/json"

    def __init__(self):
        self.key = THESPORTSDB_KEY
        logger.info("TheSportsDBClient ready")

    @retry_on_failure
    def search_team(self, team_name):
        r = requests.get(f"{self.BASE_URL}/{self.key}/searchteams.php",
                         params={"t": team_name}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

class BallDontLieClient:
    BASE_URL = "https://api.balldontlie.io/v1"

    def __init__(self):
        self.headers = {"Authorization": BALLDONTLIE_KEY} if BALLDONTLIE_KEY else {}
        logger.info("BallDontLieClient ready")

    @retry_on_failure
    def get_players(self, search=""):
        r = requests.get(f"{self.BASE_URL}/players", headers=self.headers,
                         params={"search": search}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()