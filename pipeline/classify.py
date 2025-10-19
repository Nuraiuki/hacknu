from typing import Dict
from openai import OpenAI
import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

def classify_segment(rec: Dict) -> str:
    """Сложная классификация с OpenAI LLM."""
    if _client is None:
        return "other"  # Fallback если OpenAI не доступен

    # Преобразуем rubrics в строку, соединяя элементы списка
    rubrics_str = ", ".join(rec.get("rubrics", [])) if rec.get("rubrics") else ""
    
    # Собираем текст для анализа
    text = " ".join([
        str(rec.get("name", "")),
        str(rec.get("category_raw", "")),
        rubrics_str,
        str(rec.get("generated", {}).get("seo_description", "")),
    ]).strip()

    # Отладочный вывод
    print(f"Classifying: {text[:100]}... (price_min_kzt={rec.get('price_min_kzt', 0)}, rating={rec.get('rating_avg', 0)}, region={rec.get('region', '')})")

    prompt = f"""Классифицируй это размещение по нише:
- lux_glamping: премиум, высокий ценовой диапазон, премиальные услуги
- family_guesthouse: для семей, детские площадки, доступные цены
- eco: природная локация, эко-услуги, активности на природе
- ethno_yurt: традиционное, культурный опыт, юрты
- mountain_cabin: горная локация, приключения

Описание: {text}
Цена мин: {rec.get('price_min_kzt', 0)}
Рейтинг: {rec.get('rating_avg', 0)}
Локация: {rec.get('region', '')}

Верни только название ниши."""
    try:
        response = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=50,
        )
        segment = response.choices[0].message.content.strip().lower()
        print(f"Classified as: {segment}")
        return segment
    except Exception as e:
        print(f"Classification error: {e}")
        return "other"