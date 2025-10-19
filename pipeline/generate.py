# pipeline/generate.py
from __future__ import annotations

import os
import json
from typing import Dict, List, Tuple, Optional

# Официальный Python SDK
# pip install openai>=1.0.0
try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # graceful fallback

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Инициализация клиента (если ключ есть и SDK установлен)
_client: Optional["OpenAI"] = None
if OPENAI_API_KEY and OpenAI is not None:
    _client = OpenAI()  # ключ берётся из OPENAI_API_KEY


# ---------------------------
# ВСПОМОГАТЕЛЬНЫЕ ШАБЛОНЫ
# ---------------------------

def _coalesce_str(x) -> str:
    if x is None:
        return ""
    return x if isinstance(x, str) else str(x)

def _segment_tag(seg: str | None) -> str:
    seg = (seg or "").strip()
    return seg or "generic"

def _short_location(rec: Dict) -> str:
    region = _coalesce_str(rec.get("region"))
    address = _coalesce_str(rec.get("address"))
    if region and address:
        return f"{region} • {address}"
    return region or address or "Казахстан"

def _highlights_from_rec(rec: Dict) -> List[str]:
    feats = []
    photos = rec.get("photos_count") or 0
    rating = rec.get("rating_avg")
    if photos and photos >= 5:
        feats.append("много фото")
    if rating:
        feats.append(f"рейтинг ~{rating}")
    if rec.get("website"):
        feats.append("официальный сайт")
    if rec.get("instagram"):
        feats.append("активный Instagram")
    if rec.get("phone"):
        feats.append("прямой контакт")
    return feats[:5]

def analyze_reviews(rec: Dict, reviews: List[str] = []) -> float:
    """Тональность отзывов с LLM."""
    if not reviews:
        return 0.5  # Neutral
    system = "Анализируй тональность отзывов: верни score 0-1 (1=positive)."
    user = "\n".join(reviews[:5])  # Top 5
    resp = _chat(system, user)
    try:
        return float(resp)
    except:
        return 0.5

def tag_image(rec: Dict) -> str:
    """Простой tag по описанию (замените на BLIP если добавите HF)."""
    system = "По описанию определи тип: yurt, glamping, etc."
    user = _record_text(rec)
    return _chat(system, user) or "other"

def generate_for_records(records: List[Dict], limit=20, model=DEFAULT_MODEL):
    out = []
    for rec in records[:limit]:
        r = dict(rec)
        # ... (существующий desc и outreach)
        # Добавим reviews если из Google (предполагаем подтягивание)
        reviews = []  # TODO: Подтяните из Google Details API если нужно
        r["sentiment_score"] = analyze_reviews(r, reviews)
        r["image_tag"] = tag_image(r)
        out.append(r)
    return out

# ---------------------------
# ПРИГОТОВЛЕНИЕ ПОДАЧИ ДЛЯ LLM
# ---------------------------

def _build_description_prompt(rec: Dict) -> Tuple[str, str]:
    """Возвращает (system, user) для Chat Completions."""
    system = (
        "Ты — маркетолог travel-ниши для mytravel.kz. "
        "Пиши на русском живой, информативный текст (150–300 слов) без воды, SEO-дружелюбно, но без переспама. "
        "Структура: 1) короткий жирный заголовок (<= 10 слов); 2) 2 абзаца описания; 3) 3–5 буллетов преимуществ. "
        "Учитывай сегмент: lux_glamping / family_guesthouse / eco / ethno_yurt / mountain_cabin. "
        "Не обещай точные цены, можно упоминать ориентир (примерный уровень). "
        "Без эмодзи, без маркетинговых штампов типа «лучший в мире»."
    )

    payload = {
        "name": rec.get("name"),
        "segment": _segment_tag(rec.get("segment")),
        "location": _short_location(rec),
        "features": {
            "capacity": rec.get("capacity"),
            "has_site": bool(rec.get("website")),
            "has_instagram": bool(rec.get("instagram")),
            "photos_count": rec.get("photos_count") or 0,
            "rating_avg": rec.get("rating_avg"),
            "rating_count": rec.get("rating_count"),
        },
        "price_range_hint": {
            "min_kzt": rec.get("price_min_kzt"),
            "max_kzt": rec.get("price_max_kzt"),
        },
        "highlights": _highlights_from_rec(rec),
        "nature_tag": "mountain" if rec.get("segment") == "mountain_cabin" else None,
    }

    user = (
        "Сгенерируй описание карточки размещения для сайта mytravel.kz по JSON ниже.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return system, user


def _build_outreach_prompt(rec: Dict, channel: str, variant: str) -> Tuple[str, str]:
    """Возвращает (system, user) для Chat Completions по outreach."""
    system = (
        "Ты — аккаунт-менеджер mytravel.kz. Напиши короткое персонализированное сообщение владельцу объекта. "
        "Учитывай канал (email/whatsapp/instagram/telegram), тон — вежливый и лаконичный, без навязчивости. "
        "Используй плейсхолдеры {demo_link} и {cta} (оставь как есть). "
        "Язык: русский. Без эмодзи."
    )

    seg = _segment_tag(rec.get("segment"))
    name = _coalesce_str(rec.get("name"))
    region = _coalesce_str(rec.get("region"))
    ups = _highlights_from_rec(rec)

    style_hint = {
        "A": "нейтрально-деловой, 3–4 предложения",
        "B": "чуть более sales, фокус на выгоде и экономии времени, 3–4 предложения",
    }.get(variant.upper(), "нейтрально-деловой")

    payload = {
        "channel": channel,
        "variant": variant,
        "object": {
            "name": name,
            "segment": seg,
            "region": region,
            "highlights": ups,
        },
        "cta_options": [
            "Давайте созвонимся на 10 минут?",
            "Подключим бесплатный тест-листинг на 14 дней — ок?",
        ],
    }

    user = (
        f"Сгенерируй персональное сообщение ({channel}, вариант {variant}). "
        "Обязательно вставь название и сегмент. В конце добавь {cta} и {demo_link}. "
        "Без лишних формальностей, 2–5 предложений.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return system, user


# ---------------------------
# ОСНОВНЫЕ ФУНКЦИИ ГЕНЕРАЦИИ
# ---------------------------

def _chat(system: str, user: str, model: str = DEFAULT_MODEL, temperature: float = 0.7, max_tokens: int = 450) -> str:
    """
    Вызов Chat Completions. Требует:
      - pip install openai (официальный SDK)
      - переменная окружения OPENAI_API_KEY
    Если клиента нет — вернёт пустую строку.
    """
    if _client is None:
        return ""
    resp = _client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def generate_description(
    rec: Dict,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 500,
) -> str:
    """
    Возвращает SEO-описание (150–300 слов).
    Если нет API-ключа — отдаёт безопасный шаблон.
    """
    system, user = _build_description_prompt(rec)
    text = _chat(system, user, model=model, temperature=temperature, max_tokens=max_tokens)
    if text:
        return text

    # Fallback (без API): простой шаблон
    name = _coalesce_str(rec.get("name") or "Объект размещения")
    loc = _short_location(rec)
    seg = rec.get("segment") or "размещение"
    ups = _highlights_from_rec(rec)
    bullets = "\n".join([f"- {u}" for u in ups]) if ups else "- удобное расположение\n- контакт на странице"
    return (
        f"**{name} — {seg} ({loc})**\n\n"
        f"{name} — уютное место для отдыха в локации {loc}. Подходит для гостей, ценящих комфорт и близость к природе. "
        f"На mytravel.kz вы сможете быстро связаться с владельцем и уточнить доступность, цены и условия проживания.\n\n"
        "Преимущества:\n" + bullets
    )


def generate_outreach(
    rec: Dict,
    channel: str = "email",   # email | whatsapp | instagram | telegram
    variant: str = "A",       # A | B
    model: str = DEFAULT_MODEL,
    temperature: float = 0.5,
    max_tokens: int = 300,
) -> Dict[str, str]:
    """
    Возвращает словарь:
      { 'channel': ..., 'template_id': 'outreach-{channel}-{variant}', 'message': '...текст...' }
    Если нет API-ключа — отдаёт безопасный шаблон.
    """
    system, user = _build_outreach_prompt(rec, channel, variant)
    msg = _chat(system, user, model=model, temperature=temperature, max_tokens=max_tokens)
    if not msg:
        # Fallback
        name = _coalesce_str(rec.get("name") or "ваш объект")
        seg = _segment_tag(rec.get("segment"))
        region = _coalesce_str(rec.get("region"))
        msg = (
            f"Здравствуйте! Нашли ваш {seg} «{name}» в {region}. "
            "Подготовили демо-страницу на mytravel.kz с фото и описанием — {demo_link}. "
            "Готовы подключить тест-листинг и запустить промо. {cta}"
        )

    return {
        "channel": channel,
        "template_id": f"outreach-{channel}-{variant}".lower(),
        "message": msg.strip(),
    }


def generate_for_records(
    records: List[Dict],
    limit: int = 20,
    model: str = DEFAULT_MODEL,
) -> List[Dict]:
    """
    Проходит по топ-объектам (например, уже отсортированным hot/warm),
    добавляет поля:
      rec['generated']['seo_description']
      rec['generated']['outreach'] = {'channel','template_id','message'}
    Возвращает обновлённый список (копии словарей).
    """
    out: List[Dict] = []
    for i, rec in enumerate(records[:limit]):
        r = dict(rec)  # копия
        # генерим описание
        desc = generate_description(rec=rec, model=model)
        # по сегменту подберём канал по умолчанию
        default_channel = "email"
        if r.get("instagram"):
            default_channel = "instagram"
        elif r.get("phone"):
            default_channel = "whatsapp"

        outreach = generate_outreach(rec=rec, channel=default_channel, variant="A", model=model)

        r.setdefault("generated", {})
        r["generated"]["seo_description"] = desc
        r["generated"]["outreach"] = outreach
        out.append(r)
    return out
