import time
from typing import Tuple, Dict
from pipeline.geo import haversine_km, POI
from openai import OpenAI
import os

# Инициализация OpenAI клиента
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Текущая дата и время (10:33 AM +05, 19 октября 2025)
CURRENT_TIME = time.mktime(time.strptime("2025-10-19 10:33:00", "%Y-%m-%d %H:%M:%S"))

def agent_network_activity(rec: Dict) -> float:
    """Агент: Оценка активности в сети (0-2)."""
    score = 0.0
    if rec.get("instagram"):
        score += 1.0  # Наличие аккаунта
    rating_count = rec.get("rating_count", 0)
    if rating_count > 20:  # Условно высокая активность
        score += 1.0 * min(1.0, rating_count / 100)  # Нормировка до 1
    return min(2.0, score)

def agent_data_completeness(rec: Dict) -> float:
    """Агент: Оценка полноты данных (0-2)."""
    score = 0.0
    if rec.get("phone") or rec.get("website"):
        score += 1.0
    if rec.get("photos_count", 0) > 2:
        score += 0.5
    if rec.get("generated", {}).get("seo_description"):
        score += 0.5
    return min(2.0, score)

def agent_popularity(rec: Dict) -> float:
    """Агент: Оценка популярности (0-3)."""
    score = 0.0
    rating = rec.get("rating_avg", 0)
    if rating >= 4.5:
        score += 1.5
    elif rating >= 3.5:
        score += 1.0
    rating_count = rec.get("rating_count", 0)
    if rating_count > 100:
        score += 1.5
    elif rating_count > 20:
        score += 0.5
    return min(3.0, score)

def agent_fill_potential(rec: Dict) -> float:
    """Агент: Оценка потенциала заполняемости (0-2)."""
    score = 0.0
    price_min = rec.get("price_min_kzt", 0)
    if price_min > 30000:
        score += 1.0
    elif price_min > 10000:
        score += 0.5
    capacity = rec.get("capacity", 0)
    if not capacity and _client:
        try:
            prompt = f"Оцените примерную вместимость (число человек) на основе: {rec.get('name', '')}, {rec.get('category_raw', '')}, {rec.get('generated', {}).get('seo_description', '')}. Верните только число."
            response = _client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=10,
            )
            capacity = int(response.choices[0].message.content.strip())
            rec["capacity"] = capacity  # Обновляем запись
        except Exception:
            capacity = 0
    if capacity > 10:
        score += 0.5
    lat, lon = rec.get("lat"), rec.get("lon")
    if lat and lon:
        min_distance = min((haversine_km(lat, lon, *poi) for poi in POI.values()), default=1000)
        if min_distance < 15:  # Близость < 15 км
            score += 0.5
    return min(2.0, score)

def agent_target_audience(rec: Dict) -> float:
    """Агент: Оценка соответствия ЦА (0-2)."""
    segment = rec.get("segment", "other")
    # Сезонный буст: осень (октябрь) — эко и горы популярнее
    season_boost = 1.0
    if time.gmtime(CURRENT_TIME).tm_mon == 10:  # Октябрь 2025
        season_boost = {"eco": 1.2, "mountain_cabin": 1.2}.get(segment, 1.0)
    audience_weights = {
        "lux_glamping": 2.0 * season_boost,    # Премиум
        "family_guesthouse": 1.5 * season_boost,  # Семьи
        "eco": 1.2 * season_boost,           # Эко-туризм
        "ethno_yurt": 1.0 * season_boost,    # Культурный опыт
        "mountain_cabin": 1.3 * season_boost,  # Молодежь/приключения
        "other": 1.0 * season_boost,
    }
    return min(2.0, audience_weights.get(segment, 1.0))

def agent_commercial_potential(rec: Dict) -> float:
    """Агент: Оценка коммерческого потенциала (0-2)."""
    score = 0.0
    price_min = rec.get("price_min_kzt", 0)
    if price_min > 25000:
        score += 1.0
    elif price_min > 15000:
        score += 0.5
    if rec.get("rating_avg", 0) >= 4.0:
        score += 0.5
    if rec.get("website"):
        score += 0.5
    return min(2.0, score)

def score(rec: Dict) -> Tuple[float, str]:
    """Главный агент: Объединяет оценки всех агентов."""
    if not rec:
        return 0.0, "cold"

    # Сбор оценок от агентов
    network_activity = agent_network_activity(rec)
    data_completeness = agent_data_completeness(rec)
    popularity = agent_popularity(rec)
    fill_potential = agent_fill_potential(rec)
    target_audience = agent_target_audience(rec)
    commercial_potential = agent_commercial_potential(rec)

    total_score = (network_activity + data_completeness + popularity + fill_potential + target_audience + commercial_potential) / 6 * 10

    if total_score >= 7:
        tier = "hot"
    elif total_score >= 4:
        tier = "warm"
    else:
        tier = "cold"

    return round(total_score, 2), tier