import sqlite3
import os

db_path = r"C:\Users\nguyen.huynh\.codex\sqlite\codex-dev.db"
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    tables = cur.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    print("Tables:", tables)
    for table in tables:
        tname = table[0]
        schema = cur.execute(f"PRAGMA table_info({tname});").fetchall()
        print(f"\n--- Table: {tname} ---")
        for col in schema:
            print("  ", col)
        count = cur.execute(f"SELECT COUNT(*) FROM {tname};").fetchall()
        print(f"  Total rows: {count[0][0]}")
        sample = cur.execute(f"SELECT * FROM {tname} LIMIT 3;").fetchall()
        print(f"  Sample rows: {sample}")
