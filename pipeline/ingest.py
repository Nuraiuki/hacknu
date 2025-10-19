import os, json, pathlib, time, random
import requests
from dotenv import load_dotenv

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyAH-3sLRLN2l6g6p7OeuELqnFEqGvykVG0")

RAW_DIR = pathlib.Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

def safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s)

def get_google_place_details(place_id: str) -> dict:
    url = "https://maps.googleapis.com/maps/api/place/details/json"
    params = {
        "place_id": place_id,
        "fields": "formatted_phone_number,website,opening_hours,price_level",
        "key": GOOGLE_API_KEY,
    }
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        if data.get("status") == "OK":
            return data.get("result", {})
        else:
            print(f"Details API error for {place_id}: {data.get('status')}")
            return {}
    except Exception as e:
        print(f"Details API error: {e}")
        return {}

def search_google_places(query, region, page_token=None, max_results=20):
    base_url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    params = {
        "query": f"{query} in {region} Kazakhstan",
        "key": GOOGLE_API_KEY,
        "language": "ru",
        "region": "kz",
    }
    if page_token:
        params["pagetoken"] = page_token
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()
        results = data.get("results", [])
        for result in results:
            details = get_google_place_details(result["place_id"])
            result.update({
                "phone": details.get("formatted_phone_number"),
                "website": details.get("website"),
                "schedule": details.get("opening_hours", {}).get("weekday_text", []),
                "price_level": details.get("price_level"),
            })
        return results, data.get("next_page_token")
    except Exception as e:
        print(f"Google Places error: {e}")
        return [], None

def batch_collect(queries, regions, pages=2, page_size=50, sources=["google"]):
    all_rows = []
    for reg in regions:
        for q in queries:
            if "google" in sources:
                results = []
                next_token = None
                for _ in range(pages):
                    batch, next_token = search_google_places(q, reg, next_token)
                    results.extend(batch)
                    if not next_token:
                        break
                    time.sleep(2)
                all_rows.append({"region": reg, "query": q, "payload": {"results": results}, "source": "google"})
                path = RAW_DIR / f"{safe_name(reg)}_{safe_name(q)}_google.json"
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump({"results": results}, fh, ensure_ascii=False, indent=2)
    return all_rows

if __name__ == "__main__":
    batch_collect(["glamping"], ["Almaty"], pages=2, sources=["google"])