"""
db.py — طبقة قاعدة البيانات (SQLite) لحفظ سجل الفحوصات.

ملاحظات:
- كل الاستعلامات Parameterized لمنع SQL Injection.
- اسم العمود "current" مكتوب بين علامتي اقتباس لأن CURRENT كلمة محجوزة في SQL.
- مسار القاعدة الافتراضي بجانب الكود، ويمكن تغييره بالمتغير DIAGNOSES_DB_PATH.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

DB_PATH = Path(os.getenv("DIAGNOSES_DB_PATH", str(Path(__file__).with_name("diagnoses.db"))))

SCHEMA = """
CREATE TABLE IF NOT EXISTS diagnoses (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT    NOT NULL,
    voltage        REAL    NOT NULL,
    "current"      REAL    NOT NULL,
    temperature    REAL    NOT NULL,
    symptoms       TEXT,
    diagnosis      TEXT    NOT NULL,
    confidence     REAL    NOT NULL,
    rules_fired    TEXT,
    ai_explanation TEXT
);
CREATE INDEX IF NOT EXISTS idx_diagnoses_created_at ON diagnoses (created_at);
CREATE INDEX IF NOT EXISTS idx_diagnoses_diagnosis  ON diagnoses (diagnosis);
"""


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """اتصال قصير العمر: Commit عند النجاح، Rollback عند الخطأ، وإغلاق دائماً."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """إنشاء الجدول إن لم يكن موجوداً (آمن للاستدعاء المتكرر)."""
    with _connect() as conn:
        conn.executescript(SCHEMA)


def add_diagnosis(
    voltage: float,
    current: float,
    temperature: float,
    symptoms: Dict[str, Any],
    diagnosis: str,
    confidence: float,
    rules_fired: List[Dict[str, Any]],
    ai_explanation: str,
) -> int:
    """إضافة فحص جديد وإرجاع رقمه (id)."""
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO diagnoses
               (created_at, voltage, "current", temperature, symptoms,
                diagnosis, confidence, rules_fired, ai_explanation)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                float(voltage),
                float(current),
                float(temperature),
                json.dumps(symptoms, ensure_ascii=False),
                diagnosis,
                float(confidence),
                json.dumps(rules_fired, ensure_ascii=False),
                ai_explanation,
            ),
        )
        return int(cur.lastrowid)


def get_all(limit: int = 1000) -> List[Dict[str, Any]]:
    """كل الفحوصات، الأحدث أولاً."""
    with _connect() as conn:
        rows = conn.execute(
            'SELECT id, created_at, voltage, "current" AS current, temperature, symptoms, '
            "diagnosis, confidence, rules_fired, ai_explanation "
            "FROM diagnoses ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_by_id(record_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            'SELECT id, created_at, voltage, "current" AS current, temperature, symptoms, '
            "diagnosis, confidence, rules_fired, ai_explanation "
            "FROM diagnoses WHERE id = ?",
            (int(record_id),),
        ).fetchone()
    return dict(row) if row else None


def delete_all() -> int:
    """حذف كل السجلات (يُستخدم لتجهيز العرض). يرجع عدد المحذوف."""
    with _connect() as conn:
        return conn.execute("DELETE FROM diagnoses").rowcount


def get_stats() -> Dict[str, Any]:
    """إحصائيات للوحة التحليلات: الإجمالي، متوسط الثقة، تكرار الأعطال، النشاط اليومي."""
    with _connect() as conn:
        total, avg_conf = conn.execute(
            "SELECT COUNT(*), COALESCE(AVG(confidence), 0) FROM diagnoses"
        ).fetchone()
        by_fault = conn.execute(
            "SELECT diagnosis, COUNT(*) AS count, AVG(confidence) AS avg_confidence "
            "FROM diagnoses GROUP BY diagnosis ORDER BY count DESC, diagnosis"
        ).fetchall()
        per_day = conn.execute(
            "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS count "
            "FROM diagnoses GROUP BY day ORDER BY day"
        ).fetchall()
    return {
        "total": int(total),
        "avg_confidence": float(avg_conf),
        "by_fault": [dict(r) for r in by_fault],
        "per_day": [dict(r) for r in per_day],
    }
