import cloudscraper
from bs4 import BeautifulSoup
from nba_api.stats.endpoints import leaguegamelog
from nba_api.stats.static import players, teams
from loguru import logger
from .config import TIMEOUT, retry_on_failure

class BBRefScraper:
    BASE_URL = "https://www.basketball-reference.com"

    def __init__(self):
        self.scraper = cloudscraper.create_scraper()
        logger.info("BBRefScraper ready")

    @retry_on_failure
    def get_season_averages(self, season_year):
        r = self.scraper.get(f"{self.BASE_URL}/leagues/NBA_{season_year}_per_game.html",
                             timeout=TIMEOUT)
        r.raise_for_status()
        return BeautifulSoup(r.text, "lxml")

class NBAStatsScraper:
    def __init__(self):
        logger.info("NBAStatsScraper ready")

    @retry_on_failure
    def get_game_log(self, season="2023-24"):
        return leaguegamelog.LeagueGameLog(season=season).get_data_frames()[0]

    def find_player(self, name):
        return players.find_players_by_full_name(name)

    def find_team(self, name):
        return teams.find_teams_by_full_name(name)