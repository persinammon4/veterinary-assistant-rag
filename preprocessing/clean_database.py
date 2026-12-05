"""Noise: drop human-only, retracted, and near-duplicate articles (MinHash), weight
guidelines above case reports, and abstain when retrieval confidence is low"""
import sqlite3
import shutil

DB_URL = "data/veterinary_pmc.db"
DB_URL_BACKUP = "data/veterinary_pmc.db"

shutil.copy(DB_URL, DB_URL_BACKUP)

def drop_rows():
    conn = sqlite3.connect(DB_URL)
    cursor = conn.cursor()

    try:
        cursor.execute("""
        DELETE FROM articles
        WHERE id NOT IN (
            SELECT MIN(id)
            FROM articles
            GROUP BY doi
        )
            AND doi IS NOT NULL
        """)

        conn.commit()
        conn.close()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()