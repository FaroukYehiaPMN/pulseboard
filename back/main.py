import asyncio
import os
import pickle
import random
from datetime import datetime

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="PulseBoard API",
    description="CityPulse Urban Dashboard — MVP Bordeaux · École PMN 2026",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────
CITIES = {
    "paris":     {"lat": 48.8566, "lon": 2.3522},
    "lyon":      {"lat": 45.7640, "lon": 4.8357},
    "bordeaux":  {"lat": 44.8378, "lon": -0.5792},
    "marseille": {"lat": 43.2965, "lon": 5.3698},
    "lille":     {"lat": 50.6292, "lon": 3.0573},
}

OWM_KEY      = os.getenv("OPENWEATHER_API_KEY")
AGENDA_KEY   = os.getenv("OPENAGENDA_API_KEY")

# ── ML Model (loaded once at startup) ─────────────────────────────────────
try:
    with open("ml/model.pkl", "rb") as f:
        ml_model = pickle.load(f)
    print("ML model loaded")
except Exception:
    ml_model = None
    print("ml/model.pkl not found — prediction endpoint uses fallback")


# ── Helpers ────────────────────────────────────────────────────────────────
def validate_city(city: str) -> str:
    city = city.lower()
    if city not in CITIES:
        raise HTTPException(
            status_code=404,
            detail=f"City '{city}' not supported. Available: {list(CITIES.keys())}",
        )
    return city


def _weather_score(current: dict) -> float:
    """Returns 0-100 score based on temperature and conditions."""
    temp = current["temp"]
    desc = current["description"].lower()

    if 18 <= temp <= 24:
        temp_score = 100
    elif 10 <= temp < 18 or 24 < temp <= 30:
        temp_score = 70
    elif 0 <= temp < 10 or 30 < temp <= 35:
        temp_score = 40
    else:
        temp_score = 20

    bad_conditions = ["pluie", "rain", "orage", "thunder", "neige", "snow", "brouillard", "fog"]
    ok_conditions  = ["nuage", "cloud", "couvert", "overcast"]

    if any(w in desc for w in bad_conditions):
        cond_score = 30
    elif any(w in desc for w in ok_conditions):
        cond_score = 65
    else:
        cond_score = 100

    return round(temp_score * 0.6 + cond_score * 0.4, 1)


def _air_score(aqi: int) -> float:
    """Returns 0-100 score based on AQI value."""
    if aqi <= 50:   return 100.0
    if aqi <= 100:  return 75.0
    if aqi <= 150:  return 50.0
    if aqi <= 200:  return 25.0
    return 10.0


def _events_score(events: list) -> float:
    """Returns 0-100 score — 5 events = 100."""
    return min(len(events) * 20, 100)


def _aqi_meta(aqi: int) -> dict:
    """Returns color label and health advice for a given AQI value."""
    if aqi <= 50:
        return {"color": "green",  "label": "Bon",                          "advice": "Bon pour les activités outdoor"}
    if aqi <= 100:
        return {"color": "yellow", "label": "Modéré",                       "advice": "Qualité acceptable — personnes sensibles, soyez prudentes"}
    if aqi <= 150:
        return {"color": "orange", "label": "Mauvais pour groupes sensibles","advice": "Évitez le sport intensif en extérieur"}
    return     {"color": "red",    "label": "Mauvais",                       "advice": "Restez à l'intérieur, évitez toute activité outdoor"}


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """Healthcheck endpoint — used by Render to verify the service is alive."""
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.get("/api/weather/{city}", tags=["Data"])
async def get_weather(city: str):
    """
    Current weather + 24h forecast for the given city.
    Source: OpenWeatherMap · updated every hour.
    """
    city = validate_city(city)
    coords = CITIES[city]

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            "https://api.openweathermap.org/data/2.5/forecast",
            params={
                "lat": coords["lat"],
                "lon": coords["lon"],
                "appid": OWM_KEY,
                "units": "metric",
                "lang": "fr",
                "cnt": 8,  # 8 × 3h = 24h
            },
        )

    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"OpenWeatherMap error: {resp.text}")

    data = resp.json()
    current = data["list"][0]

    forecast = [
        {
            "time": item["dt_txt"],
            "temp": round(item["main"]["temp"], 1),
            "feels_like": round(item["main"]["feels_like"], 1),
            "humidity": item["main"]["humidity"],
            "description": item["weather"][0]["description"],
            "icon": item["weather"][0]["icon"],
        }
        for item in data["list"]
    ]

    return {
        "city": city,
        "current": {
            "temp": round(current["main"]["temp"], 1),
            "feels_like": round(current["main"]["feels_like"], 1),
            "humidity": current["main"]["humidity"],
            "wind_speed": round(current["wind"]["speed"] * 3.6, 1),  # m/s → km/h
            "description": current["weather"][0]["description"],
            "icon": current["weather"][0]["icon"],
        },
        "forecast_24h": forecast,
        "updated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/air/{city}", tags=["Data"])
async def get_air_quality(city: str):
    """
    Air quality index (AQI), PM2.5 and NO2 for the given city.
    Source: OpenWeatherMap Air Pollution API · updated every hour.
    """
    city = validate_city(city)
    coords = CITIES[city]

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            "https://api.openweathermap.org/data/2.5/air_pollution",
            params={
                "lat": coords["lat"],
                "lon": coords["lon"],
                "appid": OWM_KEY,
            },
        )

    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Air Pollution API error: {resp.text}")

    data = resp.json()
    components = data["list"][0]["components"]

    # OpenWeatherMap returns AQI on a 1-5 scale — convert to 0-500
    raw_aqi = data["list"][0]["main"]["aqi"]
    aqi_map = {1: 20, 2: 60, 3: 110, 4: 175, 5: 280}
    aqi = aqi_map.get(raw_aqi, 100)

    meta = _aqi_meta(aqi)

    return {
        "city": city,
        "aqi": aqi,
        "label": meta["label"],
        "color": meta["color"],
        "advice": meta["advice"],
        "pm25": round(components.get("pm2_5", 0), 2),
        "no2": round(components.get("no2", 0), 2),
        "updated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/events/{city}", tags=["Data"])
async def get_events(city: str):
    """
    Next 5 public events in the city.
    Source: OpenAgenda API · updated daily.
    """
    city = validate_city(city)

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            "https://api.openagenda.com/v2/events",
            params={
                "key": AGENDA_KEY,
                "search[city]": city.capitalize(),
                "size": 5,
                "sort": "timingsWithFeatured.asc",
            },
        )

    if resp.status_code != 200:
        # Non-blocking fallback — events missing won't break the whole dashboard
        return {
            "city": city,
            "events": [],
            "warning": "OpenAgenda unavailable",
            "updated_at": datetime.utcnow().isoformat(),
        }

    raw = resp.json()
    events = []
    for item in raw.get("events", [])[:5]:
        title = item.get("title", {})
        if isinstance(title, dict):
            title = title.get("fr") or title.get("en") or "Événement"
        location = item.get("location", {})
        events.append({
            "id": item.get("uid"),
            "name": title,
            "date": (item.get("firstTiming") or {}).get("begin", ""),
            "location": location.get("name", ""),
            "category": (item.get("keywords") or ["Autre"])[0],
        })

    return {
        "city": city,
        "events": events,
        "updated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/score/{city}", tags=["Analytics"])
async def get_urban_score(city: str):
    """
    Urban score (0-100) = météo×0.4 + air×0.4 + événements×0.2.
    Defined by Océane (DAN) — see Notebook for full justification.
    """
    city = validate_city(city)

    # Fetch all three data sources concurrently
    weather, air, events_data = await asyncio.gather(
        get_weather(city),
        get_air_quality(city),
        get_events(city),
    )

    w_score = _weather_score(weather["current"])
    a_score = _air_score(air["aqi"])
    e_score = _events_score(events_data["events"])

    total = round(w_score * 0.4 + a_score * 0.4 + e_score * 0.2, 1)

    return {
        "city": city,
        "score": total,
        "label": (
            "Excellent" if total >= 80
            else "Bon"    if total >= 60
            else "Moyen"  if total >= 40
            else "Mauvais"
        ),
        "breakdown": {
            "weather":     {"score": w_score, "weight": 0.4},
            "air_quality": {"score": a_score, "weight": 0.4},
            "events":      {"score": e_score, "weight": 0.2},
        },
        "formula": "score = météo×0.4 + air×0.4 + événements×0.2",
        "updated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/predict/{city}", tags=["AI"])
async def get_prediction(city: str):
    """
    AI prediction — AQI for the next 6 hours.
    Uses Scikit-learn model (model.pkl) if available, else rule-based fallback.
    Confidence indicator included.
    """
    city = validate_city(city)
    air = await get_air_quality(city)
    current_aqi = air["aqi"]

    if ml_model is not None:
        features = np.array([[current_aqi, air["pm25"], air["no2"]]])
        predicted = float(ml_model.predict(features)[0])
        confidence = 78
    else:
        # Simple fallback: add slight drift
        predicted = round(current_aqi * (1 + random.uniform(-0.08, 0.08)), 1)
        confidence = 60

    # Build hourly forecast over 6h with small random walk
    forecast = []
    val = predicted
    for h in range(1, 7):
        val = max(0, round(val + random.uniform(-4, 4), 1))
        forecast.append({"hour": f"+{h}h", "aqi": val})

    meta = _aqi_meta(int(predicted))

    return {
        "city": city,
        "type": "aqi",
        "current_aqi": current_aqi,
        "predicted_aqi_6h": round(predicted, 1),
        "forecast": forecast,
        "confidence": confidence,
        "color": meta["color"],
        "label": meta["label"],
        "model": "scikit-learn" if ml_model else "fallback",
        "updated_at": datetime.utcnow().isoformat(),
    }