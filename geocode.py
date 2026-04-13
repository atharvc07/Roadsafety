"""
geocode.py  —  location name -> lat/lng + bounding box  +  live weather
Uses OpenStreetMap Nominatim (free, no API key) and Open-Meteo (free, no API key).
"""

import requests
from datetime import datetime


def geocode_location(location_name: str) -> dict:
    """
    Convert a US place name -> lat/lng + bounding box.
    Nominatim returns boundingbox as [south_lat, north_lat, west_lng, east_lng].
    We expose it so the heatmap can fill the exact city area.
    """
    url    = "https://nominatim.openstreetmap.org/search"
    params = {
        "q":              location_name,
        "format":         "json",
        "addressdetails": 1,
        "limit":          5,
        "countrycodes":   "us",
    }
    headers = {"User-Agent": "TrafficAccidentPredictor/1.0"}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=8)
        resp.raise_for_status()
        results = resp.json()
    except requests.RequestException as e:
        raise ValueError(f"Geocoding request failed: {e}")

    if not results:
        raise ValueError(
            f"Location '{location_name}' not found in the US. "
            "Try 'Las Vegas, Nevada' or 'Houston, Texas'."
        )

    suggestions = []
    for r in results:
        bb   = r.get("boundingbox", [])
        bbox = None
        if len(bb) == 4:
            try:
                south, north, west, east = (float(x) for x in bb)
                MAX_SPAN = 1.5
                if north - south > MAX_SPAN:
                    mid = (north + south) / 2
                    north, south = mid + MAX_SPAN/2, mid - MAX_SPAN/2
                if east - west > MAX_SPAN:
                    mid = (east + west) / 2
                    east, west = mid + MAX_SPAN/2, mid - MAX_SPAN/2
                bbox = {
                    "south": round(south, 6),
                    "north": round(north, 6),
                    "west":  round(west,  6),
                    "east":  round(east,  6),
                }
            except Exception:
                bbox = None

        suggestions.append({
            "display_name": r.get("display_name", "Unknown"),
            "lat":          float(r["lat"]),
            "lng":          float(r["lon"]),
            "type":         r.get("type", ""),
            "importance":   float(r.get("importance", 0)),
            "bbox":         bbox,
        })

    return {"query": location_name, "best": suggestions[0], "suggestions": suggestions}


def fetch_live_weather(lat: float, lng: float) -> dict:
    """Fetch current weather from Open-Meteo (free, no key)."""
    url    = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude":           lat,
        "longitude":          lng,
        "current":            "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,surface_pressure,visibility,wind_speed_10m",
        "temperature_unit":   "fahrenheit",
        "wind_speed_unit":    "mph",
        "precipitation_unit": "inch",
        "timezone":           "auto",
    }
    try:
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        raise ValueError(f"Weather API failed: {e}")

    cur = data.get("current", {})
    if not cur:
        raise ValueError("Weather API returned no data.")

    temp_f   = float(cur.get("temperature_2m",       65.0))
    wc_f     = float(cur.get("apparent_temperature", temp_f))
    hum      = float(cur.get("relative_humidity_2m", 60.0))
    pres_in  = round(float(cur.get("surface_pressure", 1013.0)) * 0.02953, 2)
    vis_mi   = round(float(cur.get("visibility", 10000.0)) * 0.000621371, 2)
    wind_mph = float(cur.get("wind_speed_10m", 8.0))
    precip   = float(cur.get("precipitation",  0.0))

    now = datetime.now()
    h   = now.hour
    return {
        "temperature":         round(temp_f, 1),
        "wind_chill":          round(wc_f,   1),
        "humidity":            round(hum,    1),
        "pressure":            pres_in,
        "visibility":          vis_mi,
        "wind_speed":          round(wind_mph, 1),
        "precipitation":       round(precip,   3),
        "hour":                h,
        "day_of_week":         now.weekday(),
        "month":               now.month,
        "is_weekend":          1 if now.weekday() >= 5 else 0,
        "is_rush_hour":        1 if (7<=h<=9) or (16<=h<=18) else 0,
        "weather_description": _desc(temp_f, precip, vis_mi, wind_mph),
        "fetched_at":          now.strftime("%Y-%m-%d %H:%M"),
    }


def _desc(temp_f, precip, vis_mi, wind_mph):
    p = []
    if   temp_f < 32:  p.append("Freezing")
    elif temp_f < 50:  p.append("Cold")
    elif temp_f > 90:  p.append("Hot")
    else:              p.append("Mild")
    if   precip > 0.5: p.append("Heavy Rain")
    elif precip > 0.1: p.append("Rain")
    elif precip > 0:   p.append("Drizzle")
    if   vis_mi < 0.5: p.append("Dense Fog")
    elif vis_mi < 3:   p.append("Foggy")
    if   wind_mph > 30: p.append("Very Windy")
    elif wind_mph > 15: p.append("Windy")
    return " · ".join(p) if p else "Clear"