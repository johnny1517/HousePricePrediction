import os
import sqlite3
from contextlib import closing
from datetime import datetime


def get_db_path(database_file: str = 'database.db'):
    # Put DB alongside app.py by default
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, database_file)


def connect_db(database_file: str = 'database.db'):
    db_path = get_db_path(database_file)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(database_file: str = 'database.db'):
    conn = connect_db(database_file)
    with closing(conn):
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                area REAL NOT NULL,
                bedrooms INTEGER NOT NULL,
                bathrooms INTEGER NOT NULL,
                floors INTEGER NOT NULL,
                parking INTEGER NOT NULL,
                location REAL NOT NULL,
                year_built INTEGER NOT NULL,
                predicted_price REAL NOT NULL,
                confidence REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()


def now_iso():
    return datetime.utcnow().isoformat(timespec='seconds') + 'Z'

