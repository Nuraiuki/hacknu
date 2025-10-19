from rapidfuzz import fuzz  
import time  
from math import radians, sin, cos, sqrt, atan2

def name_sim(a: str, b: str) -> float:
    return fuzz.ratio((a or "").lower(), (b or "").lower()) / 100.0  # Levenshtein-like

def haversine(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2): return 1e9
    R = 6371_000
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    return 2 * R * atan2(sqrt(a), sqrt(1 - a))


def dedupe(records: list[dict]) -> list[dict]:
    out = []
    seen_by_phone = {}
    seen_timestamps = {} 
    for r in records:
        ph = r.get("phone")
        if ph and ph in seen_by_phone:
            continue
        merged = False
        for o in out:
            dist = haversine(r.get("lat"), r.get("lon"), o.get("lat"), o.get("lon"))
            sim = name_sim(r.get("name", ""), o.get("name", ""))
            if dist < 200 and sim > 0.85:  # Улучшенный threshold
                # Merge: prefer Google if better data
                if r["source"] == "google" and o["source"] == "2gis":
                    out[out.index(o)] = r  # Замена
                merged = True
                break
        if not merged:
            r["timestamp"] = time.time()  # Для novelty
            out.append(r)
            if ph: seen_by_phone[ph] = True
            seen_timestamps[r["id"]] = r["timestamp"]
    # Фильтрация: completeness > 0.5
    out = [r for r in out if sum(1 for k in ["name", "lat", "lon", "phone"] if r.get(k)) / 4 > 0.5]
    return out