
import argparse
import re
import sqlite3
import time
import requests

from difflib import SequenceMatcher
from urllib.parse import quote

OPENALEX_API = "https://api.openalex.org/works"
USER_AGENT = "VeterinaryRAG-CitationLookup/1.0"

def normalize_doi(doi):
    """Remove DOI URL prefixes and normalize the DOI."""
    if not doi:
        return None

    doi = doi.strip()
    doi = re.sub(
        r"^https?://(dx\.)?doi\.org/",
        "",
        doi,
        flags=re.IGNORECASE
    )

    return doi.strip().lower() or None

def normalize_title(title):
    """Normalize titles for comparison."""
    if not title:
        return ""

    title = title.lower()
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    return " ".join(title.split())

def title_similarity(title1, title2):
    return SequenceMatcher(
        None,
        normalize_title(title1),
        normalize_title(title2)
    ).ratio()

class OpenAlexClient:

    def __init__(self, email=None):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT
        })

        self.email = email
        self.last_request_time = 0

    def request(self, params):
        """Make a rate-limited API request with retries."""

        # Keep requests approximately one second apart.
        elapsed = time.time() - self.last_request_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

        if self.email:
            params["mailto"] = self.email

        for attempt in range(5):
            try:
                response = self.session.get(
                    OPENALEX_API,
                    params=params,
                    timeout=30
                )
                self.last_request_time = time.time()

                if response.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue

                response.raise_for_status()
                return response.json()

            except requests.RequestException as exc:
                if attempt == 4:
                    print(f"API request failed: {exc}")
                    return None

                time.sleep(2 ** attempt)

        return None

    def lookup_by_doi(self, doi):
        """Look up an article using its DOI."""

        doi = normalize_doi(doi)
        if not doi:
            return None

        doi_url = f"https://doi.org/{doi}"

        data = self.request({
            "filter": f"doi:{doi_url}",
            "select": "id,doi,title,cited_by_count",
            "per_page": 5
        })

        if not data:
            return None

        results = data.get("results", [])

        # Confirm that the returned DOI actually matches.
        for work in results:
            if normalize_doi(work.get("doi")) == doi:
                return work

        return None

    def lookup_by_title(self, title, threshold=0.92):
        """Search by title and verify the returned title."""

        if not title:
            return None

        data = self.request({
            "search": title,
            "select": "id,doi,title,cited_by_count",
            "per_page": 10
        })

        if not data:
            return None

        best_match = None
        best_score = 0

        for work in data.get("results", []):
            score = title_similarity(
                title,
                work.get("title", "")
            )

            if score > best_score:
                best_score = score
                best_match = work

        if best_match and best_score >= threshold:
            return best_match

        return None

    def lookup_article(self, title, doi=None):
        """Try DOI first, then fall back to title search."""

        if doi:
            work = self.lookup_by_doi(doi)
            if work:
                return work, "DOI"

        work = self.lookup_by_title(title)
        if work:
            return work, "TITLE"

        return None, None

def add_citation_column(conn):
    """Add citation_count if it does not already exist."""

    columns = {
        row[1]
        for row in conn.execute("PRAGMA table_info(articles)")
    }

    if "citation_count" not in columns:
        conn.execute(
            "ALTER TABLE articles ADD COLUMN citation_count INTEGER"
        )
        conn.commit()
        print("Added citation_count column.")

def find_column(columns, requested, candidates):
    """Find a column, allowing common schema variations."""

    if requested:
        if requested not in columns:
            raise ValueError(f"Column not found: {requested}")
        return requested

    for candidate in candidates:
        if candidate in columns:
            return candidate

    raise ValueError(
        f"Could not find a column among: {candidates}. "
        "Specify it using a command-line argument."
    )

def run(db_path, title_column=None, doi_column=None,
        refresh=False, email=None):

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    try:
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(articles)")
        }

        if not columns:
            raise ValueError("Could not find the articles table.")

        title_column = find_column(
            columns,
            title_column,
            ["title", "article_title", "display_title"]
        )

        # DOI is optional.
        if doi_column:
            if doi_column not in columns:
                raise ValueError(f"Column not found: {doi_column}")
        else:
            doi_column = next(
                (c for c in ["doi", "DOI"] if c in columns),
                None
            )

        add_citation_column(conn)

        # Quote identifiers to safely handle column names.
        title_sql = '"' + title_column.replace('"', '""') + '"'
        doi_sql = (
            '"' + doi_column.replace('"', '""') + '"'
            if doi_column else "NULL"
        )

        where_clause = (
            "" if refresh else "WHERE citation_count IS NULL"
        )

        query = f"""
            SELECT rowid AS db_rowid,
                   {title_sql} AS article_title,
                   {doi_sql} AS article_doi
            FROM articles
            {where_clause}
        """

        articles = conn.execute(query).fetchall()

        print(f"Articles to process: {len(articles)}")

        client = OpenAlexClient(email=email)

        matched = 0
        unmatched = 0
        errors = 0

        for i, article in enumerate(articles, start=1):

            title = article["article_title"]
            doi = article["article_doi"]

            if not title and not doi:
                unmatched += 1
                continue

            try:
                work, match_method = client.lookup_article(
                    title,
                    doi
                )

                if work is None:
                    unmatched += 1
                    print(f"[{i}/{len(articles)}] No match: {title}")
                    continue

                citation_count = work.get("cited_by_count")

                if citation_count is None:
                    unmatched += 1
                    continue

                conn.execute(
                    """
                    UPDATE articles
                    SET citation_count = ?
                    WHERE rowid = ?
                    """,
                    (citation_count, article["db_rowid"])
                )

                matched += 1

                print(
                    f"[{i}/{len(articles)}] "
                    f"{citation_count} citations "
                    f"({match_method}): {title}"
                )

                # Commit periodically.
                if matched % 50 == 0:
                    conn.commit()

            except Exception as exc:
                errors += 1
                print(f"Error processing {title}: {exc}")

        conn.commit()

        print("\n========== SUMMARY ==========")
        print(f"Processed:  {len(articles)}")
        print(f"Matched:    {matched}")
        print(f"Unmatched:  {unmatched}")
        print(f"Errors:     {errors}")

    finally:
        conn.close()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Add OpenAlex citation counts to SQLite articles."
    )

    parser.add_argument(
        "--db",
        required=True,
        help="Path to SQLite database"
    )

    parser.add_argument(
        "--title-column",
        default=None,
        help="Article title column (auto-detected by default)"
    )

    parser.add_argument(
        "--doi-column",
        default=None,
        help="DOI column (auto-detected by default)"
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-query articles that already have citation counts"
    )

    parser.add_argument(
        "--email",
        default=None,
        help="Email address for OpenAlex API identification"
    )

    args = parser.parse_args()

    run(
        db_path=args.db,
        title_column=args.title_column,
        doi_column=args.doi_column,
        refresh=args.refresh,
        email=args.email
    )