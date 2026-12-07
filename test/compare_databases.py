
import sqlite3
import sys
from pathlib import Path
from collections import Counter
import hashlib


def connect(path):
    return sqlite3.connect(
        f"file:{Path(path).resolve()}?mode=ro",
        uri=True
    )


def get_tables(conn):
    return {
        row[0]
        for row in conn.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table'
        """)
    }


def get_columns(conn, table):
    return [
        row[1]
        for row in conn.execute(f'PRAGMA table_info("{table}")')
    ]


def find_column(columns, candidates):
    for candidate in candidates:
        for col in columns:
            if col.lower() == candidate.lower():
                return col
    return None


def count_rows(conn, table):
    return conn.execute(
        f'SELECT COUNT(*) FROM "{table}"'
    ).fetchone()[0]


def get_ids(conn, table, column):
    if not column:
        return set()

    return {
        str(row[0])
        for row in conn.execute(
            f'SELECT DISTINCT "{column}" FROM "{table}" '
            f'WHERE "{column}" IS NOT NULL'
        )
    }


def get_duplicate_count(conn, table, column):
    if not column:
        return 0

    return conn.execute(f"""
        SELECT COALESCE(SUM(n - 1), 0)
        FROM (
            SELECT COUNT(*) AS n
            FROM "{table}"
            WHERE "{column}" IS NOT NULL
            GROUP BY "{column}"
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]


def hash_text(text):
    normalized = " ".join(str(text).lower().split())
    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def get_chunk_hashes(conn, table, text_column):
    rows = conn.execute(
        f'SELECT "{text_column}" FROM "{table}" '
        f'WHERE "{text_column}" IS NOT NULL'
    )

    return Counter(hash_text(row[0]) for row in rows)


def compare_table_counts(pre, clean, table):
    print(f"\n{'=' * 50}")
    print(f"TABLE: {table}")
    print("=" * 50)

    before = count_rows(pre, table)
    after = count_rows(clean, table)

    print(f"Before cleaning: {before:,}")
    print(f"After cleaning:  {after:,}")
    print(f"Difference:      {after - before:+,}")

    if before:
        print(f"Retention:       {after / before * 100:.2f}%")


def compare_articles(pre, clean):
    table = "articles"

    if table not in get_tables(pre) or table not in get_tables(clean):
        print("\nArticles table missing from one database.")
        return

    pre_cols = get_columns(pre, table)
    clean_cols = get_columns(clean, table)

    pre_id = find_column(pre_cols, ["pmcid", "article_id"])
    clean_id = find_column(clean_cols, ["pmcid", "article_id"])

    if not pre_id or not clean_id:
        print("\nCould not find article ID column.")
        return

    before = get_ids(pre, table, pre_id)
    after = get_ids(clean, table, clean_id)

    removed = before - after
    retained = before & after
    added = after - before

    print("\nARTICLE ID COMPARISON")
    print("-" * 50)
    print(f"Before:   {len(before):,}")
    print(f"After:    {len(after):,}")
    print(f"Retained: {len(retained):,}")
    print(f"Removed:  {len(removed):,}")
    print(f"Added:    {len(added):,}")

    print("\nSample removed articles:")
    for item in sorted(removed)[:20]:
        print(item)

    print("\nDuplicate PMCIDs:")
    print("Before:", get_duplicate_count(pre, table, pre_id))
    print("After: ", get_duplicate_count(clean, table, clean_id))


def compare_chunks(pre, clean):
    table = "chunks"

    if table not in get_tables(pre) or table not in get_tables(clean):
        print("\nChunks table missing from one database.")
        return

    pre_col = find_column(
        get_columns(pre, table),
        ["text", "chunk_text", "content"]
    )
    clean_col = find_column(
        get_columns(clean, table),
        ["text", "chunk_text", "content"]
    )

    if not pre_col or not clean_col:
        print("\nCould not find chunk text column.")
        return

    before = get_chunk_hashes(pre, table, pre_col)
    after = get_chunk_hashes(clean, table, clean_col)

    before_unique = set(before)
    after_unique = set(after)

    print("\nCHUNK CONTENT COMPARISON")
    print("-" * 50)
    print(f"Before: {sum(before.values()):,}")
    print(f"After:  {sum(after.values()):,}")

    print(f"Unique chunks before: {len(before_unique):,}")
    print(f"Unique chunks after:  {len(after_unique):,}")

    print(f"Shared unique chunks: {len(before_unique & after_unique):,}")
    print(f"Removed unique chunks: {len(before_unique - after_unique):,}")
    print(f"New unique chunks: {len(after_unique - before_unique):,}")

    before_duplicates = sum(n - 1 for n in before.values())
    after_duplicates = sum(n - 1 for n in after.values())

    print(f"\nExact duplicate rows before: {before_duplicates:,}")
    print(f"Exact duplicate rows after:  {after_duplicates:,}")


def main():
    if len(sys.argv) != 3:
        print(
            "Usage: python compare_databases.py "
            "pre_cleaned.db cleaned.db"
        )
        sys.exit(1)

    pre_path, clean_path = sys.argv[1:3]

    if not Path(pre_path).is_file():
        sys.exit(f"Database not found: {pre_path}")

    if not Path(clean_path).is_file():
        sys.exit(f"Database not found: {clean_path}")

    pre = connect(pre_path)
    clean = connect(clean_path)

    try:
        print("\nVETERINARY RAG DATABASE COMPARISON")
        print("=" * 50)

        print("\nPre-cleaned tables:", sorted(get_tables(pre)))
        print("Cleaned tables:    ", sorted(get_tables(clean)))

        for table in ["articles", "chunks"]:
            if table in get_tables(pre) and table in get_tables(clean):
                compare_table_counts(pre, clean, table)

        compare_articles(pre, clean)
        compare_chunks(pre, clean)

        print("\nCOMPARISON FINISHED")

    finally:
        pre.close()
        clean.close()


if __name__ == "__main__":
    main()

def ask_database_count():
    #     if not Path(pre_path).is_file():
    #     sys.exit(f"Database not found: {pre_path}")

    # if not Path(clean_path).is_file():
    #     sys.exit(f"Database not found: {clean_path}")

    # pre = connect(pre_path)
    pass
