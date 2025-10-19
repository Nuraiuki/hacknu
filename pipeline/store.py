import sqlite3
import json
from typing import List, Dict  # Добавляем импорт

DB_PATH = "data/mytravel.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS places
                 (id TEXT PRIMARY KEY, data JSON)''')
    conn.commit()
    conn.close()

def store_records(records: List[Dict]):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    for r in records:
        status = "new" if r.get("timestamp") else "updated"
        c.execute("INSERT OR REPLACE INTO places (id, data) VALUES (?, ?)",
                  (r["id"], json.dumps(r)))
        # Добавьте status в r если нужно
    conn.commit()
    conn.close()

def load_records() -> List[Dict]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT data FROM places")
    return [json.loads(row[0]) for row in c.fetchall()]