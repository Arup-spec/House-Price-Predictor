"""Session-isolated SQLite persistence for EstateIQ prediction history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import DB_PATH


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the prediction history table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                city TEXT NOT NULL,
                location TEXT NOT NULL,
                area_sqft REAL NOT NULL,
                bedrooms INTEGER NOT NULL,
                resale INTEGER NOT NULL,
                model_algorithm TEXT NOT NULL,
                model_version TEXT NOT NULL,
                predicted_inr REAL NOT NULL,
                predicted_lakhs REAL NOT NULL,
                price_per_sqft REAL NOT NULL,
                interval_low_inr REAL,
                interval_high_inr REAL,
                reliability_tier TEXT,
                inputs_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_session ON prediction_history(session_id, id DESC)"
        )
        conn.commit()


def save_prediction(
    session_id: str,
    prediction_result: Dict[str, Any],
    model_version: str = "2.0.0",
    db_path: Path = DB_PATH,
) -> int:
    """Persist one prediction strictly scoped to `session_id`."""
    init_db(db_path)
    validated = prediction_result["validated_input"]
    interval = prediction_result.get("prediction_interval") or {}
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history (
                session_id, created_at_utc, city, location, area_sqft, bedrooms,
                resale, model_algorithm, model_version, predicted_inr, predicted_lakhs,
                price_per_sqft, interval_low_inr, interval_high_inr, reliability_tier, inputs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(session_id),
                now_utc,
                str(validated["City"]),
                str(validated["Location"]),
                float(validated["Area"]),
                int(validated["No. of Bedrooms"]),
                int(validated.get("Resale", 0)),
                str(prediction_result.get("model_algorithm", "Unknown")),
                str(model_version),
                float(prediction_result["predicted_price_inr"]),
                float(prediction_result["predicted_price_lakhs"]),
                float(prediction_result["estimated_price_per_sqft"]),
                interval.get("low_inr"),
                interval.get("high_inr"),
                str(prediction_result.get("reliability_tier", "Standard")),
                json.dumps(validated),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_session_history(session_id: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch only records belonging to `session_id` (prevents cross-user leakage)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at_utc, city, location, area_sqft, bedrooms,
                   CASE WHEN resale = 1 THEN 'Resale' ELSE 'New' END AS sale_type,
                   model_algorithm, model_version, predicted_lakhs, predicted_inr,
                   price_per_sqft, interval_low_inr, interval_high_inr, reliability_tier
            FROM prediction_history
            WHERE session_id = ?
            ORDER BY id DESC
            """,
            (str(session_id),),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def delete_prediction(record_id: int, session_id: str, db_path: Path = DB_PATH) -> int:
    """Delete a single history entry only if it belongs to `session_id`."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE id = ? AND session_id = ?",
            (int(record_id), str(session_id)),
        )
        conn.commit()
        return int(cur.rowcount)


def clear_session_history(session_id: str, db_path: Path = DB_PATH) -> int:
    """Clear all history entries belonging to `session_id`."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE session_id = ?",
            (str(session_id),),
        )
        conn.commit()
        return int(cur.rowcount)


def get_aggregate_usage_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Return anonymized aggregate prediction metrics for Admin Monitoring."""
    init_db(db_path)
    with _connect(db_path) as conn:
        summary = conn.execute(
            """
            SELECT COUNT(*) AS total_predictions,
                   COUNT(DISTINCT session_id) AS unique_sessions,
                   AVG(area_sqft) AS avg_area,
                   AVG(bedrooms) AS avg_bedrooms,
                   AVG(predicted_lakhs) AS avg_predicted_lakhs
            FROM prediction_history
            """
        ).fetchone()
        by_city_rows = conn.execute(
            """
            SELECT city, COUNT(*) AS predictions, ROUND(AVG(predicted_lakhs), 2) AS avg_lakhs
            FROM prediction_history
            GROUP BY city
            ORDER BY predictions DESC
            """
        ).fetchall()
        sample_df = pd.read_sql_query(
            "SELECT area_sqft AS Area, bedrooms AS \"No. of Bedrooms\" FROM prediction_history ORDER BY id DESC LIMIT 500",
            conn,
        )

    return {
        "total_predictions": int(summary["total_predictions"] or 0),
        "unique_sessions": int(summary["unique_sessions"] or 0),
        "avg_area": round(float(summary["avg_area"] or 0.0), 1),
        "avg_bedrooms": round(float(summary["avg_bedrooms"] or 0.0), 2),
        "avg_predicted_lakhs": round(float(summary["avg_predicted_lakhs"] or 0.0), 2),
        "by_city": pd.DataFrame([dict(r) for r in by_city_rows]),
        "recent_numeric_inputs": sample_df,
    }
