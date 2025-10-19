from typing import Dict, Tuple
import re
import phonenumbers

URL_RE = re.compile(r'https?://[^\s"\'<>]+', re.IGNORECASE)

def to_e164(raw_phone: str | None) -> str | None:
    if not raw_phone:
        return None
    digits = re.sub(r"[^\d+]", "", raw_phone)
    try:
        pn = phonenumbers.parse(digits, "KZ")
        if phonenumbers.is_valid_number(pn):
            return phonenumbers.format_number(pn, phonenumbers.PhoneNumberFormat.E164)
    except Exception:
        pass
    return None

def normalize_from_google(item: Dict, region: str | None = None) -> Dict:
    geometry = item.get("geometry", {}).get("location", {})
    photos = item.get("photos", []) or []
    price_level = item.get("price_level", 0)
    price_min_map = {0: 0, 1: 5000, 2: 10000, 3: 20000, 4: 40000}
    price_min_kzt = price_min_map.get(price_level, 0)
    price_max_kzt = price_min_kzt * 1.5 if price_min_kzt else 0  # Оценка max = min * 1.5
    schedule = item.get("schedule", []) or "No schedule"
    rec = {
        "id": item.get("place_id"),
        "name": item.get("name") or "Unnamed Google Place",
        "region": region or "Kazakhstan",
        "address": item.get("formatted_address") or "No address",
        "lat": geometry.get("lat"),
        "lon": geometry.get("lng"),
        "phone": to_e164(item.get("phone")),
        "website": item.get("website"),
        "instagram": item.get("instagram") or "No instagram",  # Извлечь из website если нужно
        "rating_avg": item.get("rating") or 0,
        "rating_count": item.get("user_ratings_total") or 0,
        "photos_count": len(photos),
        "category_raw": ", ".join(item.get("types", [])),
        "rubrics": item.get("types", []) or ["lodging"],
        "attributes": item.get("attributes", {}) or {"default": "lodging"},
        "schedule": schedule,
        "price_min_kzt": price_min_kzt,
        "price_max_kzt": price_max_kzt,
        "capacity": item.get("capacity") or 0,  # Заполним в score
        "source": "google",
    }
    if rec["website"] and "instagram" in rec["website"].lower():
        rec["instagram"] = rec["website"]
    return rec

def normalize(item: Dict, region: str, source: str):
    if source == "google":
        return normalize_from_google(item, region)
    return {}