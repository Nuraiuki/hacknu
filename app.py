import os
import json
import glob
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# semsearch + geo
from pipeline.semsearch import build_index, search as sem_search
from pipeline.geo import POI, haversine_km

# pipeline modules
from pipeline.ingest import batch_collect
from pipeline.normalize import normalize
from pipeline.dedupe import dedupe
from pipeline.classify import classify_segment
from pipeline.score import score
from pipeline.export import export_csv, export_json
from pipeline.report import build_report
from pipeline.generate import generate_for_records, generate_description, generate_outreach
from pipeline.store import init_db, store_records, load_records

# Инициализация БД
init_db()

load_dotenv()

# ---------- Streamlit setup ----------
st.set_page_config(page_title="mytravel MVP", layout="wide")
st.title("mytravel.kz — MVP Data Agents")

# Regions from .env
regions = [r.strip() for r in os.getenv("REGIONS", "Almaty").split(",")]

# Search queries (keywords) for Google and Instagram
DEFAULT_QUERIES = [
    "glamping",
    "yurt",
    "guesthouse",
    "eco lodge",
    "mountain cabin",
]

# Session state
if "records" not in st.session_state:
    st.session_state.records = load_records()  # Загрузка из БД
if "view" not in st.session_state:
    st.session_state.view = []
# Семантический индекс (records, matrix)
if "sem_idx" not in st.session_state:
    st.session_state.sem_idx = ([], np.zeros((0,)))

# ---------- Agent Chain Function ----------
def run_agent_chain(queries, regions):
    st.info("Запуск цепочки агентов...")
    st.write("Сбор данных из Google Places и Instagram...")
    raw_data = batch_collect(queries, regions, pages=2, sources=["google", "instagram"])

    raw_items = []
    for item in raw_data:
        region = item["region"]
        source = item["source"]
        if source == "google":
            items = item["payload"]["results"]
            for it in items:
                raw_items.append((region, it, source))
        elif source == "instagram":
            items = item["payload"]["results"]
            for it in items:
                raw_items.append((region, it, source))

    # AgentParse: Нормализация
    st.write("Нормализация данных...")
    norm = [normalize(it, rg, src) for rg, it, src in raw_items]
    st.write(f"Normalized items: {len(norm)}")

    # AgentValidate: Дедупликация и фильтрация
    st.write("Дедупликация и валидация...")
    unique = dedupe(norm)
    st.write(f"Deduplicated items: {len(unique)}")

    # AgentClassify: Сегментация
    st.write("Классификация по нишам...")
    for o in unique:
        o["segment"] = classify_segment(o)

    # AgentScore: Оценка
    st.write("Оценка приоритета...")
    for o in unique:
        s, tier = score(o)
        o["priority_score"] = s
        o["priority_tier"] = tier

    # AgentEnrich: Обогащение
    st.write("Обогащение данными (генерация описаний и outreach)...")
    enriched = generate_for_records(unique, limit=50)
    st.write(f"Enriched items: {len(enriched)}")

    # AgentStore: Сохранение
    st.write("Сохранение результатов в БД...")
    store_records(enriched)
    st.session_state.records = enriched
    st.session_state.sem_idx = build_index(enriched)

    st.success(f"Обработано и сохранено: {len(enriched)} объектов")
    return enriched

# ---------- Controls: Collect / Process ----------
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("1) Собрать данные (Google + Instagram)"):
        batch_collect(DEFAULT_QUERIES, regions, pages=2, sources=["google", "instagram"])
        st.success("Сырые данные сохранены в data/raw/")

with col2:
    if st.button("2) Запустить цепочку агентов (Обработать → Дедуп → Сегм. → Скор. → Обогатить)"):
        if not glob.glob("data/raw/*.json"):
            st.warning("Сначала соберите данные с помощью кнопки 'Собрать'.")
        else:
            run_agent_chain(DEFAULT_QUERIES, regions)

with col3:
    gen_count = st.number_input("Сгенерировать описаний (шт.):", 1, 50, 10, 1)
    if st.button("3) Сгенерировать описания + Outreach"):
        if not st.session_state.records:
            st.warning("Сначала соберите и обработайте данные.")
        else:
            sorted_recs = sorted(
                st.session_state.records,
                key=lambda x: x.get("priority_score") or 0,
                reverse=True,
            )
            enriched = generate_for_records(sorted_recs, limit=int(gen_count))
            enriched_ids = {r.get("id") for r in enriched}
            merged = []
            for r in st.session_state.records:
                if r.get("id") in enriched_ids:
                    e = next(er for er in enriched if er.get("id") == r.get("id"))
                    merged.append(e)
                else:
                    merged.append(r)
            st.session_state.records = merged
            st.session_state.sem_idx = build_index(merged)
            store_records(merged)
            st.success(f"Сгенерировано текстов для {len(enriched)} объектов")

# ---------- Filters ----------
st.divider()
st.subheader("Фильтры и просмотр")

seg = st.multiselect(
    "Сегменты",
    ["lux_glamping", "family_guesthouse", "eco", "ethno_yurt", "mountain_cabin"],
)
tier = st.multiselect("Приоритет", ["hot", "warm", "cold"])
min_score = st.slider("Мин. score", 0.0, 10.0, 0.0, 0.5)

st.subheader("Поиск по естественному запросу")
q = st.text_input("Например: 'курорт рядом с озером, семейный, баня' или 'люкс купола near:Медеу 12'", "")

st.caption(
    "Гео-оператор: near:<POI> <км>. Примеры: 'near:Медеу 10', 'near:Кольсай 25'. "
    "Доступные POI: " + ", ".join(POI.keys())
)

def parse_near(query: str):
    """Возвращает (очищенный_запрос, poi_name|None, km|None)."""
    if "near:" not in query:
        return query.strip(), None, None
    part = query.split("near:", 1)[1].strip()
    toks = part.split()
    km, name = None, None
    for i, t in enumerate(reversed(toks)):
        if t.isdigit():
            km = int(t)
            name = " ".join(toks[: len(toks) - i - 1]).strip()
            break
    if not name:
        name = part
        km = 20
    cleaned = query.replace(f"near:{part}", "").strip()
    return cleaned, name, km

clean_q, near_name, near_km = parse_near(q)

# Build view
records = st.session_state.records or []

# Семантический поиск
if clean_q:
    idx_records, M = st.session_state.get("sem_idx", (records, np.zeros((0,))))
    pairs = sem_search(idx_records if idx_records else records,
                       M if M is not None else np.zeros((0,)),
                       clean_q,
                       top_k=500)
    cand = [r for _, r in pairs]
else:
    cand = records

# Стандартные фильтры
filtered = [
    o for o in cand
    if (not seg or o.get("segment") in seg)
    and (not tier or o.get("priority_tier") in tier)
    and (o.get("priority_score") or 0) >= min_score
]

# Гео-фильтр near:
if near_name:
    center = POI.get(near_name)
    if center:
        cx, cy = center
        filtered = [
            o for o in filtered
            if (haversine_km(o.get("lat"), o.get("lon"), cx, cy) or 1e9) <= (near_km or 20)
        ]

view = filtered
st.session_state.view = view

st.write(f"Найдено объектов: **{len(records)}**, в выборке: **{len(view)}**")
st.dataframe(view, width="stretch")

# ---------- Details panel ----------
st.divider()
st.subheader("Карточка объекта (по ID)")

sel_id = st.text_input("Введите ID объекта из таблицы для предпросмотра", "")
if sel_id:
    picked = next((r for r in records if str(r.get("id")) == str(sel_id)), None)
    if not picked:
        st.warning("Объект с таким ID не найден в текущих данных.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Основное**")
            st.json(
                {
                    "id": picked.get("id"),
                    "name": picked.get("name"),
                    "segment": picked.get("segment"),
                    "priority_score": picked.get("priority_score"),
                    "priority_tier": picked.get("priority_tier"),
                    "region": picked.get("region"),
                    "address": picked.get("address"),
                    "phone": picked.get("phone"),
                    "website": picked.get("website"),
                    "instagram": picked.get("instagram"),
                    "rating_avg": picked.get("rating_avg"),
                    "rating_count": picked.get("rating_count"),
                    "photos_count": picked.get("photos_count"),
                }
            )
        with c2:
            st.write("**Сгенерированный контент**")
            gen = picked.get("generated") or {}
            st.markdown(gen.get("seo_description") or "_Ещё не сгенерировано_")
            out = gen.get("outreach") or {}
            if out:
                st.code(out.get("message", ""), language="markdown")

        st.write("**Сгенерировать/перегенерировать для этой карточки**")
        colA, colB, colC, colD = st.columns(4)
        with colA:
            if st.button("Описание (LLM)"):
                txt = generate_description(picked)
                picked.setdefault("generated", {})
                picked["generated"]["seo_description"] = txt
                st.success("Описание обновлено")
        with colB:
            if st.button("Outreach: Email A"):
                msg = generate_outreach(picked, channel="email", variant="A")
                picked.setdefault("generated", {})
                picked["generated"]["outreach"] = msg
                st.success("Outreach (Email A) обновлён")
        with colC:
            if st.button("Outreach: WhatsApp A"):
                msg = generate_outreach(picked, channel="whatsapp", variant="A")
                picked.setdefault("generated", {})
                picked["generated"]["outreach"] = msg
                st.success("Outreach (WhatsApp A) обновлён")
        with colD:
            if st.button("Outreach: Instagram B"):
                msg = generate_outreach(picked, channel="instagram", variant="B")
                picked.setdefault("generated", {})
                picked["generated"]["outreach"] = msg
                st.success("Outreach (Instagram B) обновлён")

# ---------- Export & Report ----------
st.divider()
st.subheader("Экспорт и отчёт")

c1, c2, c3 = st.columns(3)
with c1:
    if st.button("Экспорт CSV (выборка)"):
        path = export_csv(st.session_state.view)
        st.success(f"CSV сохранён: {path}")

with c2:
    if st.button("Экспорт JSON (выборка)"):
        path = export_json(st.session_state.view)
        st.success(f"JSON сохранён: {path}")

with c3:
    if st.button("Сделать отчёт (выборка)"):
        path = build_report(st.session_state.view)
        st.success(f"Отчёт сохранён: {path}")

# ---------- Footer ----------
st.caption(
    "MVP pipeline: Google + Instagram → normalize/dedupe → segment (LLM) → score → (LLM) descriptions/outreach → semantic search + near: → export/report"
)