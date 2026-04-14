import requests
from riotwatcher import LolWatcher
from loguru import logger
from .config import RIOT_API_KEY, STEAM_API_KEY, TIMEOUT, retry_on_failure
from collections import defaultdict


class RiotClient:
    def __init__(self, region="na1"):
        self.region  = region
        self.watcher = LolWatcher(RIOT_API_KEY)
        logger.info(f"RiotClient ready - region: {region}")

    @retry_on_failure
    def get_summoner(self, summoner_name):
        return self.watcher.summoner.by_name(self.region, summoner_name)

    @retry_on_failure
    def get_match_history(self, puuid, count=10):
        return self.watcher.match.matchlist_by_puuid("americas", puuid, count=count)

    @retry_on_failure
    def get_match_detail(self, match_id):
        return self.watcher.match.by_id("americas", match_id)


class DraftAnalyzer:
    """
    Analyzes LoL/Valorant draft phases.
    - Win rate by champion/agent composition
    - Counter-pick suggestions
    - Meta trend tracking via recent match history
    """

    # Static counter-pick map (expandable with real data)
    LOL_COUNTERS = {
        "Yasuo":   ["Malphite", "Pantheon", "Wukong"],
        "Zed":     ["Lissandra", "Galio", "Malzahar"],
        "Jinx":    ["Draven", "Caitlyn", "Zed"],
        "Thresh":  ["Blitzcrank", "Leona", "Nautilus"],
        "Ahri":    ["Kassadin", "Fizz", "LeBlanc"],
        "Darius":  ["Vayne", "Quinn", "Fiora"],
        "Katarina":["Kassadin", "Diana", "Malzahar"],
        "Lux":     ["Zed", "Talon", "Fizz"],
    }

    VALORANT_COUNTERS = {
        "Jett":    ["Chamber", "Killjoy", "Cypher"],
        "Omen":    ["Sova", "Fade", "Skye"],
        "Sage":    ["Reyna", "Phoenix", "Neon"],
        "Sova":    ["Omen", "Viper", "Astra"],
        "Killjoy": ["Breach", "Skye", "KAY/O"],
        "Viper":   ["Sova", "Fade", "Chamber"],
        "Reyna":   ["Sage", "Skye", "Skye"],
        "Phoenix": ["Sage", "Killjoy", "Chamber"],
    }

    # Meta tier lists (S/A/B — updated manually or via scraping)
    LOL_META = {
        "S": ["Jinx", "Caitlyn", "Ahri", "Thresh", "Malphite"],
        "A": ["Yasuo", "Darius", "Lux", "Zed", "Leona"],
        "B": ["Katarina", "Omen", "Sona", "Nasus", "Garen"],
    }

    VALORANT_META = {
        "S": ["Jett", "Sova", "Killjoy", "Viper", "Skye"],
        "A": ["Omen", "Sage", "Chamber", "Fade", "Breach"],
        "B": ["Reyna", "Phoenix", "Neon", "Astra", "Harbor"],
    }

    def __init__(self):
        self.riot = RiotClient()

    def get_counter_picks(self, game: str, picks: list[str]) -> dict:
        """Return counter-pick suggestions for each pick in the draft."""
        counters = self.LOL_COUNTERS if game == "lol" else self.VALORANT_COUNTERS
        result   = {}
        for pick in picks:
            result[pick] = counters.get(pick, ["No data — check op.gg"])
        return result

    def get_meta_tiers(self, game: str) -> dict:
        """Return current meta tier list for the game."""
        return self.LOL_META if game == "lol" else self.VALORANT_META

    def analyze_composition(self, game: str, team: list[str], enemy: list[str]) -> dict:
        """
        Analyze a draft composition:
        - Tags (engage, poke, siege, etc.)
        - Estimated win rate delta vs enemy
        - Strengths and weaknesses
        """
        meta    = self.get_meta_tiers(game)
        s_tier  = set(meta.get("S", []))
        a_tier  = set(meta.get("A", []))

        def score(picks):
            return sum(3 if p in s_tier else 2 if p in a_tier else 1 for p in picks)

        team_score  = score(team)
        enemy_score = score(enemy)
        total       = team_score + enemy_score or 1
        win_rate    = round((team_score / total) * 100, 1)

        # Composition tags based on known champions
        engage_champs = {"Malphite", "Leona", "Nautilus", "Thresh", "Amumu"}
        poke_champs   = {"Lux", "Jayce", "Ezreal", "Zoe", "Sova"}
        assassins     = {"Zed", "Katarina", "Ahri", "Talon", "Jett"}

        tags = []
        team_set = set(team)
        if team_set & engage_champs:  tags.append("Engage")
        if team_set & poke_champs:    tags.append("Poke")
        if team_set & assassins:      tags.append("Assassin-heavy")
        if not tags:                  tags.append("Balanced")

        counters = self.get_counter_picks(game, team)

        return {
            "win_rate_estimate": win_rate,
            "team_score":        team_score,
            "enemy_score":       enemy_score,
            "composition_tags":  tags,
            "counter_picks":     counters,
            "meta_picks":        [p for p in team if p in s_tier | a_tier],
            "off_meta_picks":    [p for p in team if p not in s_tier | a_tier],
        }

    def get_live_meta(self, puuid: str, count: int = 20) -> dict:
        """
        Pull recent match history and compute champion pick frequency
        to track meta trends.
        """
        try:
            match_ids  = self.riot.get_match_history(puuid, count=count)
            pick_freq  = defaultdict(int)
            win_counts = defaultdict(int)

            for mid in match_ids:
                match = self.riot.get_match_detail(mid)
                for p in match["info"]["participants"]:
                    champ = p.get("championName") or p.get("characterId", "Unknown")
                    pick_freq[champ]  += 1
                    if p.get("win"):
                        win_counts[champ] += 1

            trends = []
            for champ, freq in sorted(pick_freq.items(), key=lambda x: -x[1])[:10]:
                wr = round(win_counts[champ] / freq * 100, 1) if freq else 0
                trends.append({"champion": champ, "picks": freq, "win_rate": wr})

            return {"trends": trends, "matches_analyzed": len(match_ids)}
        except Exception as e:
            logger.error(f"Live meta fetch failed: {e}")
            return {"trends": [], "matches_analyzed": 0, "error": str(e)}


class SteamClient:
    BASE_URL = "https://api.steampowered.com"

    def __init__(self):
        self.key = STEAM_API_KEY
        logger.info("SteamClient ready")

    @retry_on_failure
    def get_player_summaries(self, steam_ids):
        r = requests.get(
            f"{self.BASE_URL}/ISteamUser/GetPlayerSummaries/v2/",
            params={"key": self.key, "steamids": ",".join(steam_ids)},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        return r.json()