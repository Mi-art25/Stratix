"""
src/ai/recap.py
Generates AI-powered match recaps using Groq (primary) with Gemini fallback.
"""

import os
from typing import Optional
from groq import Groq
import google.generativeai as genai
from loguru import logger


groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


RECAP_SYSTEM_PROMPT = """You are Stratrix AI, an expert sports and esports analyst.
Your job is to generate concise, exciting, and insightful match recaps.

Rules:
- Keep recaps to 3-4 paragraphs
- Lead with the most dramatic moment
- Highlight standout player performances with specific stats
- Identify the key turning point in the match
- End with a forward-looking sentence about implications
- Use active, energetic language appropriate for sports journalism
- For esports: reference game-specific terms (rounds, kills, objectives)
- For traditional sports: reference quarters/halves, scores, key plays
"""


def build_recap_prompt(match_data: dict) -> str:
    sport = match_data.get("sport", "unknown")
    home = match_data.get("home_team", "Home Team")
    away = match_data.get("away_team", "Away Team")
    home_score = match_data.get("home_score", 0)
    away_score = match_data.get("away_score", 0)
    players = match_data.get("top_performers", [])
    events = match_data.get("key_events", [])
    date = match_data.get("date", "recently")

    performers_text = ""
    if players:
        performers_text = "Top performers:\n" + "\n".join(
            f"- {p['name']}: {p['stats']}" for p in players
        )

    events_text = ""
    if events:
        events_text = "Key events:\n" + "\n".join(
            f"- [{e.get('time', '?')}] {e['description']}" for e in events
        )

    return f"""Generate a match recap for this {sport} game played on {date}:

{home} {home_score} — {away_score} {away}

{performers_text}

{events_text}

Write the recap now:"""


async def generate_recap(match_data: dict) -> dict:
    """Generate a match recap. Returns recap text + model used."""
    prompt = build_recap_prompt(match_data)

    try:
        logger.info(f"Generating recap via Groq for match {match_data.get('match_id')}")
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": RECAP_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=600,
            temperature=0.7,
        )
        recap_text = response.choices[0].message.content.strip()
        return {
            "recap": recap_text,
            "model": "llama-3.3-70b (Groq)",
            "match_id": match_data.get("match_id"),
            "sport": match_data.get("sport"),
        }

    except Exception as groq_err:
        logger.warning(f"Groq failed: {groq_err} — falling back to Gemini")
        try:
            model = genai.GenerativeModel("gemini-2.0-flash")
            full_prompt = f"{RECAP_SYSTEM_PROMPT}\n\n{prompt}"
            response = model.generate_content(full_prompt)
            return {
                "recap": response.text.strip(),
                "model": "gemini-2.0-flash (fallback)",
                "match_id": match_data.get("match_id"),
                "sport": match_data.get("sport"),
            }
        except Exception as gemini_err:
            logger.error(f"Both models failed. Groq: {groq_err} Gemini: {gemini_err}")
            raise RuntimeError("AI recap generation failed on both providers.")