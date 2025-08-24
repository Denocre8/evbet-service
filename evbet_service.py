# evbet_service.py
import os
import time
import statistics
import asyncio
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

# ========= Environment =========
ODDS_KEY = os.getenv("ODDS_API_KEY")  # set on your hosting platform (e.g., Render)
SPORT = os.getenv("SPORT", "baseball_mlb")  # e.g., "americanfootball_nfl"
REGIONS = "us"
MARKETS = "h2h,spreads,totals"
BASE_URL = "https://api.the-odds-api.com/v4"

# Supabase (for license checks)
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_ROLE = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

if not ODDS_KEY:
    raise RuntimeError("Set the environment variable ODDS_API_KEY")

# ========= EV Helpers =========
def american_to_decimal(american: int) -> float:
    return 1 + (american / 100) if american > 0 else 1 + (100 / abs(american))

def implied_prob_from_american(american: int) -> float:
    return 1.0 / american_to_decimal(american)

def no_vig_probs(americans: List[int]) -> List[float]:
    imps = [implied_prob_from_american(a) for a in americans]
    s = sum(imps)
    return [x / s for x in imps] if s > 0 else [1 / len(imps)] * len(imps)

def ev_per_dollar(model_p: float, american: int) -> float:
    dec = american_to_decimal(american)
    return model_p * (dec - 1) - (1 - model_p)

def kelly_units(model_p: float, american: int, bankroll_units: float, kelly_fraction: float = 0.5) -> float:
    b = american_to_decimal(american) - 1
    edge = b * model_p - (1 - model_p)
    raw = edge / b if b > 0 else 0.0
    f = max(raw, 0.0)
    # safety cap at 2% of bankroll per bet
    return min(bankroll_units * kelly_fraction * f, 0.02 * bankroll_units)

# ========= Ratings (auto from last 3 days; safe fallbacks) =========
TEAM_ATTACK: Dict[str, float] = {}   # offense >1.0 is better than league avg
TEAM_DEF: Dict[str, float] = {}      # defense <1.0 allows fewer runs than league avg
_ratings_ts: float = 0               # last refresh time

async def build_team_ratings(force: bool = False):
    """Build simple attack/defense multipliers from last 3 days of scores.
       Falls back to neutral ratings if the API request fails or no recent games exist."""
    global TEAM_ATTACK, TEAM_DEF, _ratings_ts

    now = time.time()
    # refresh at most once every 30 minutes unless forced
    if not force and _ratings_ts and (now - _ratings_ts) < 1800:
        return

    url = f"{BASE_URL}/sports/{SPORT}/scores"
    params = {"daysFrom": 3, "dateFormat": "iso", "apiKey": ODDS_KEY}

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(url, params=params)
            r.raise_for_status()
            games = r.json()
    except Exception as e:
        print(f"[ratings] failed to fetch scores: {e}. Using neutral ratings.")
        TEAM_ATTACK, TEAM_DEF = {}, {}
        _ratings_ts = now
        return

    from collections import defaultdict
    team_runs_for: Dict[str, List[int]] = defaultdict(list)
    team_runs_against: Dict[str, List[int]] = defaultdict(list)

    for g in games:
        scores = g.get("scores")
        if not scores or len(scores) < 2:
            continue
        t0, t1 = scores[0], scores[1]
        team0, team1 = t0.get("name"), t1.get("name")
        try:
            s0, s1 = int(t0.get("score", 0)), int(t1.get("score", 0))
        except Exception:
            continue
        if not team0 or not team1:
            continue

        team_runs_for[team0].append(s0); team_runs_against[team0].append(s1)
        team_runs_for[team1].append(s1); team_runs_against[team1].append(s0)

    if not team_runs_for:
        TEAM_ATTACK, TEAM_DEF = {}, {}
        _ratings_ts = now
        print("[ratings] no recent scores; using neutral ratings.")
        return

    league_avg_for = statistics.mean([statistics.mean(v) for v in team_runs_for.values() if v])
    league_avg_against = statistics.mean([statistics.mean(v) for v in team_runs_against.values() if v])

    new_attack, new_def = {}, {}
    for team in team_runs_for:
        avg_for = statistics.mean(team_runs_for[team]) if team_runs_for[team] else league_avg_for
        avg_against = statistics.mean(team_runs_against[team]) if team_runs_against[team] else league_avg_against
        att = (avg_for / league_avg_for) if league_avg_for > 0 else 1.0
        deff = (avg_against / league_avg_against) if league_avg_against > 0 else 1.0
        new_attack[team] = float(att)
        new_def[team] = float(deff)

    TEAM_ATTACK = new_attack
    TEAM_DEF = new_def
    _ratings_ts = now
    print(f"[ratings] built for {len(TEAM_ATTACK)} teams")

def get_attack(team: str) -> float:
    return TEAM_ATTACK.get(team, 1.00)

def get_defense(team: str) -> float:
    return TEAM_DEF.get(team, 1.00)

def model_moneyline_prob(home_team: str, away_team: str) -> Dict[str, float]:
    """Map simple attack/defense into a home/away win probability."""
    ha, hd = get_attack(home_team), get_defense(home_team)
    aa, ad = get_attack(away_team), get_defense(away_team)
    home_strength = ha / ad
    away_strength = aa / hd
    denom = home_strength + away_strength
    if denom <= 0:
        return {"home": 0.5, "away": 0.5}
    p_home = max(0.05, min(0.95, home_strength / denom))
    return {"home": p_home, "away": 1 - p_home}

# ========= Odds Cache =========
_odds_cache: Dict[str, Any] = {"payload": None, "ts": 0}

async def fetch_odds() -> List[Dict[str, Any]]:
    now = time.time()
    if _odds_cache["payload"] and now - _odds_cache["ts"] < 60:
        return _odds_cache["payload"]
    params = {
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": "american",
        "apiKey": ODDS_KEY,
    }
    url = f"{BASE_URL}/sports/{SPORT}/odds"
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        _odds_cache["payload"], _odds_cache["ts"] = data, now
        return data

def flatten_games(odds_payload: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "game_id": g.get("id"),
            "commence_time": g.get("commence_time"),
            "home_team": g.get("home_team"),
            "away_team": g.get("away_team"),
            "bookmakers": [b.get("key") for b in g.get("bookmakers", [])],
        }
        for g in odds_payload
    ]

def get_game(payload: List[Dict[str, Any]], game_id: str) -> Optional[Dict[str, Any]]:
    for g in payload:
        if g.get("id") == game_id:
            return g
    return None

# ========= License Check (Supabase REST) =========
async def is_license_active(license_key: str) -> bool:
    if not (SUPABASE_URL and SUPABASE_SERVICE_ROLE and license_key):
        return False
    url = f"{SUPABASE_URL}/rest/v1/licenses?license_key=eq.{license_key}&select=active"
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE}",
    }
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(url, headers=headers)
            r.raise_for_status()
            rows = r.json()
            return bool(rows and rows[0].get("active"))
    except Exception as e:
        print(f"[license] check failed: {e}")
        return False

# ========= FastAPI App =========
app = FastAPI(title="EVBet Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten to your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class EvaluateReq(BaseModel):
    game_id: str
    market: str = "h2h"
    bankroll_units: float = 100
    kelly_fraction: float = 0.5

@app.get("/health")
def health():
    return {"ok": True, "sport": SPORT}

@app.get("/games")
async def list_games():
    await build_team_ratings()
    payload = await fetch_odds()
    return flatten_games(payload)

@app.post("/evaluate")
async def evaluate(req: EvaluateReq):
    await build_team_ratings()
    if req.market != "h2h":
        raise HTTPException(400, "Only market='h2h' supported in MVP")
    payload = await fetch_odds()
    g = get_game(payload, req.game_id)
    if not g:
        raise HTTPException(404, "Game not found")

    home, away = g["home_team"], g["away_team"]
    probs = model_moneyline_prob(home, away)

    picks: List[Dict[str, Any]] = []
    for book in g.get("bookmakers", []):
        for m in book.get("markets", []):
            if m.get("key") != "h2h":
                continue
            outs = m.get("outcomes", [])
            if len(outs) < 2:
                continue

            # map odds to home/away by name if available; fallback to list order
            price_map: Dict[str, int] = {}
            for o in outs:
                nm, pr = o.get("name"), int(o.get("price"))
                if nm == home:
                    price_map["home"] = pr
                if nm == away:
                    price_map["away"] = pr
            if "home" not in price_map or "away" not in price_map:
                price_map["home"] = int(outs[0]["price"])
                price_map["away"] = int(outs[1]["price"])

            americans = [price_map["home"], price_map["away"]]
            nv = no_vig_probs(americans)

            for side in ["home", "away"]:
                model_p = float(probs[side])
                odds = price_map[side]
                picks.append({
                    "book": book["key"],
                    "market": "h2h",
                    "side": side,
                    "team": home if side == "home" else away,
                    "odds": odds,
                    "model_prob": round(model_p, 4),
                    "no_vig_prob": round(nv[0] if side == "home" else nv[1], 4),
                    "edge": round(model_p - (nv[0] if side == "home" else nv[1]), 4),
                    "ev_per_dollar": round(ev_per_dollar(model_p, odds), 4),
                    "stake_units": round(kelly_units(model_p, odds, req.bankroll_units, req.kelly_fraction), 3),
                })

    picks.sort(key=lambda x: (x["ev_per_dollar"], x["edge"]), reverse=True)
    return {"matchup": f"{away} @ {home}", "best_picks": picks[:10]}

@app.get("/picks/today")
async def top_picks(request: Request):
    """
    Public endpoint.
    - Without X-License header (or inactive license): returns top 3 picks.
    - With active X-License: returns the full list.
    """
    await build_team_ratings()
    payload = await fetch_odds()

    all_picks: List[Dict[str, Any]] = []
    for g in payload:
        home, away = g["home_team"], g["away_team"]
        probs = model_moneyline_prob(home, away)
        best = None
        for book in g.get("bookmakers", []):
            for m in book.get("markets", []):
                if m.get("key") != "h2h":
                    continue
                outs = m.get("outcomes", [])
                if len(outs) < 2:
                    continue

                # map odds to home/away
                price_map: Dict[str, int] = {}
                for o in outs:
                    nm, pr = o.get("name"), int(o.get("price"))
                    if nm == home:
                        price_map["home"] = pr
                    if nm == away:
                        price_map["away"] = pr
                if "home" not in price_map or "away" not in price_map:
                    price_map["home"] = int(outs[0]["price"])
                    price_map["away"] = int(outs[1]["price"])

                americans = [price_map["home"], price_map["away"]]
                nv = no_vig_probs(americans)

                for side in ["home", "away"]:
                    model_p = float(probs[side])
                    odds = price_map[side]
                    pick = {
                        "game_id": g["id"],
                        "matchup": f"{away} @ {home}",
                        "book": book["key"],
                        "side": side,
                        "team": home if side == "home" else away,
                        "odds": odds,
                        "model_prob": round(model_p, 4),
                        "no_vig_prob": round(nv[0] if side == "home" else nv[1], 4),
                        "edge": round(model_p - (nv[0] if side == "home" else nv[1]), 4),
                        "ev_per_dollar": round(ev_per_dollar(model_p, odds), 4),
                        "stake_units": round(kelly_units(model_p, odds, 100, 0.5), 3),
                    }
                    if (best is None) or (pick["ev_per_dollar"] > best["ev_per_dollar"]):
                        best = pick
        if best:
            all_picks.append(best)

    all_picks.sort(key=lambda x: (x["ev_per_dollar"], x["edge"]), reverse=True)

    # Paywall via X-License header
    license_key = request.headers.get("X-License", "")
    pro = await is_license_active(license_key)
    return {
        "pro": pro,
        "count": len(all_picks if pro else all_picks[:3]),
        "picks": all_picks if pro else all_picks[:3],
    }

# ========= Background refresher (keeps ratings/odds warm) =========
@app.on_event("startup")
async def startup_tasks():
    async def loop():
        while True:
            try:
                await build_team_ratings(force=True)
                await fetch_odds()
            except Exception as e:
                print("[startup loop] error:", e)
            await asyncio.sleep(300)  # every 5 minutes
    asyncio.create_task(loop())
