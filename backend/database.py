"""
Same lightweight SQLite pattern as the animal detection app -
one row per flagged "phone near driver" event.
"""

import sqlite3
import threading
from pathlib import Path

DB_PATH = Path(__file__).parent / "detections.db"
_lock = threading.Lock()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS distraction_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            phone_confidence REAL NOT NULL,
            person_confidence REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def insert_event(timestamp: str, camera_id: str, filename: str,
                  phone_confidence: float, person_confidence: float):
    with _lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            INSERT INTO distraction_events (timestamp, camera_id, filename, phone_confidence, person_confidence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp, camera_id, filename, phone_confidence, person_confidence),
        )
        conn.commit()
        conn.close()


def get_all_events(limit: int = 200):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM distraction_events ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]
