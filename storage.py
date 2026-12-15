"""SQLite persistence for the local analysis workspace."""
from contextlib import closing
from datetime import datetime, timezone
import json
import secrets
import sqlite3
from uuid import uuid4

from flask import current_app, g


SUMMARY = "id, filename, class_name, crop, disease, is_healthy, confidence, created_at"


def connect(path):
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize(path, create_secret):
    with closing(connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                image BLOB NOT NULL,
                class_name TEXT NOT NULL,
                crop TEXT NOT NULL,
                disease TEXT NOT NULL,
                is_healthy INTEGER NOT NULL CHECK (is_healthy IN (0, 1)),
                confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 100),
                top_predictions TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS predictions_recent
                ON predictions(created_at DESC, id DESC);
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        if create_secret:
            db.execute("INSERT OR IGNORE INTO settings VALUES (?, ?)", ("session_key", secrets.token_hex(32)))
            return db.execute("SELECT value FROM settings WHERE key = 'session_key'").fetchone()[0]


def get_db():
    if "db" not in g:
        g.db = connect(current_app.config["DATABASE"])
    return g.db


def close_db(_error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def save_prediction(filename, image, best, top_predictions):
    record_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    db = get_db()
    with db:
        db.execute(
            """INSERT INTO predictions
               (id, filename, image, class_name, crop, disease, is_healthy, confidence, top_predictions, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (record_id, filename, image, best["name"], best["crop"], best["disease"],
             best["healthy"], top_predictions[0]["confidence"], json.dumps(top_predictions), created_at),
        )
    return record_id


def dashboard_data():
    db = get_db()
    # Both views of the records use a single snapshot.
    db.execute("BEGIN")
    with db:
        counts = db.execute("""
            SELECT COUNT(*) AS total,
                   COUNT(CASE WHEN is_healthy = 1 THEN 1 END) AS healthy,
                   COUNT(CASE WHEN is_healthy = 0 THEN 1 END) AS disease
            FROM predictions
        """).fetchone()
        recent = db.execute(
            f"SELECT {SUMMARY} FROM predictions ORDER BY created_at DESC, id DESC LIMIT 5"
        ).fetchall()
    return counts, recent


def history(query, crop, category, page, page_size):
    where = []
    parameters = []
    if query:
        where.append("OR".join(f" instr(lower({column}), lower(?)) > 0 " for column in
                                ("filename", "crop", "disease", "class_name")))
        parameters.extend([query] * 4)
    if crop:
        where.append("crop = ?")
        parameters.append(crop)
    if category:
        where.append("class_name = ?")
        parameters.append(category)
    clause = " WHERE " + " AND ".join(f"({item})" for item in where) if where else ""
    db = get_db()
    db.execute("BEGIN")
    with db:
        count = db.execute("SELECT COUNT(*) FROM predictions" + clause, parameters).fetchone()[0]
        last_page = max(1, (count + page_size - 1) // page_size)
        page = min(page, last_page)
        records = db.execute(
            f"SELECT {SUMMARY} FROM predictions" + clause
            + " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
            (*parameters, page_size, (page - 1) * page_size),
        ).fetchall()
    return records, count, page, last_page


def find_prediction(record_id, include_image=False):
    fields = f"{SUMMARY}, top_predictions"
    if include_image:
        fields += ", image"
    return get_db().execute(f"SELECT {fields} FROM predictions WHERE id = ?", (record_id,)).fetchone()


def find_image(record_id):
    return get_db().execute("SELECT image FROM predictions WHERE id = ?", (record_id,)).fetchone()


def delete_prediction(record_id):
    db = get_db()
    with db:
        return db.execute("DELETE FROM predictions WHERE id = ?", (record_id,)).rowcount == 1
