"""Noise: drop human-only, retracted, and near-duplicate articles (MinHash), weight
guidelines above case reports, and abstain when retrieval confidence is low"""
import sqlite3
import shutil
from datasketch import MinHash, MinHashLSH
import re

DB_URL = "data/veterinary_pmc.db"
DB_URL_BACKUP = "data/veterinary_pmc_backup.db"

shutil.copy(DB_URL, DB_URL_BACKUP)


def get_shingles(text, shingle_size=5):
    """Convert article text into sets of consecutive word shingles."""
    words = re.findall(r"\b[a-z0-9]+\b", (text or "").lower())

    if not words:
        return set()

    if len(words) < shingle_size:
        return {tuple(words)}

    return {
        tuple(words[i:i + shingle_size])
        for i in range(len(words) - shingle_size + 1)
    }


def create_minhash(shingles, num_perm=128):
    """Create a MinHash signature from a set of shingles."""
    mh = MinHash(num_perm=num_perm)

    for shingle in shingles:
        mh.update(" ".join(shingle).encode("utf-8"))

    return mh


def jaccard_similarity(set1, set2):
    """Calculate exact Jaccard similarity between two shingle sets."""
    if not set1 or not set2:
        return 0.0

    return len(set1 & set2) / len(set1 | set2)

def drop_rows():

    conn = sqlite3.connect(DB_URL)
    cursor = conn.cursor()

    try:
        cursor.execute("""
        DELETE FROM articles
        WHERE pmcid NOT IN (
            SELECT MIN(pmcid)
            FROM articles
            GROUP BY doi
        )
            AND doi IS NOT NULL
        """)

        cursor.execute("DELETE FROM articles WHERE human_only = 1")

        cursor.execute("DELETE FROM articles WHERE is_retracted = 1")

        cursor.execute("""
            SELECT
                a.pmcid,
                a.version,
                a.article_type,
                GROUP_CONCAT(c.chunk_text, ' ') AS full_text
            FROM articles a
            LEFT JOIN chunks c
                ON a.pmcid = c.pmcid
                AND a.version = c.version
            GROUP BY a.pmcid, a.version
        """)

        articles = cursor.fetchall()

        def article_priority(article):
            article_type = (article[2] or "").lower()

            if "guideline" in article_type:
                return 0
            if "review" in article_type:
                return 1
            if "clinical trial" in article_type:
                return 2
            if "case report" in article_type:
                return 3

            return 4
        
        articles.sort(key=article_priority)

        lsh = MinHashLSH(
            threshold=0.8,
            num_perm=128
        )

        # Store the shingle sets of retained articles for exact verification.
        retained_shingles = {}

        duplicates = []

        for pmcid, version, article_type, full_text in articles:

            shingles = get_shingles(full_text)

            # Skip articles without usable text.
            if not shingles:
                continue

            mh = create_minhash(shingles, 128)

            article_key = f"{pmcid}:{version}"

            # Retrieve approximate matches using LSH.
            candidates = lsh.query(mh)

            is_duplicate = False

            for candidate_key in candidates:

                candidate_pmcid = candidate_key.split(":")[0]

                # Do not compare different versions of the same PMC article.
                if candidate_pmcid == str(pmcid):
                    continue

                similarity = jaccard_similarity(
                    shingles,
                    retained_shingles[candidate_key]
                )

                if similarity >= 0.1:
                    is_duplicate = True
                    duplicates.append((pmcid, version, candidate_key, similarity))
                    break

            if not is_duplicate:
                lsh.insert(article_key, mh)
                retained_shingles[article_key] = shingles

        # Delete near-duplicate articles.
        for pmcid, version, _, similarity in duplicates:
            cursor.execute("""
                DELETE FROM articles
                WHERE pmcid = ? AND version = ?
            """, (pmcid, version))

        print("Near-duplicate articles removed:", len(duplicates))

        for pmcid, version, kept_article, similarity in duplicates:
            print(
                f"Removed {pmcid} v{version}; "
                f"similar to {kept_article}; "
                f"Jaccard similarity: {similarity:.3f}"
            )


        
        conn.commit()
        print("Database cleaning completed.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
