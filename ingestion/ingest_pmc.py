
"""
PMC Veterinary Literature Ingestion Pipeline

Downloads PMC Open Access veterinary articles from the
current PMC AWS Open Data bucket, parses JATS XML, extracts
metadata, and stores section-aware chunks in SQLite.

Usage:
    python ingest_pmc.py --max-articles 500

    python ingest_pmc.py --max-articles 5000 \
        --chunk-size 512 --overlap 50

    python ingest_pmc.py --max-articles 0 \
        --journal-filter

Requirements:
    pip install requests boto3 lxml tqdm
"""

import argparse
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from collections import defaultdict

import boto3
import requests

from botocore import UNSIGNED
from botocore.config import Config
from lxml import etree
from tqdm import tqdm


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BUCKET = "pmc-oa-opendata"

EUTILS = (
    "https://eutils.ncbi.nlm.nih.gov/"
    "entrez/eutils"
)

DB_PATH = "data/veterinary_pmc.db"

RAW_DIR = Path("data/raw")

EMAIL = "your_email@example.com"

REQUEST_DELAY = 0.35

# The search is deliberately focused on veterinary
# medicine and common veterinary species.

VETERINARY_QUERY = """
(
    "Veterinary Medicine"[MeSH Terms]
    OR "Veterinary Medicine"[All Fields]
    OR "Veterinary Hospitals"[MeSH Terms]
)
AND
(
    "Dogs"[MeSH Terms]
    OR "Cats"[MeSH Terms]
    OR "Horses"[MeSH Terms]
    OR "Cattle"[MeSH Terms]
    OR "Sheep"[MeSH Terms]
    OR "Goats"[MeSH Terms]
    OR "Swine"[MeSH Terms]
    OR "Rabbits"[MeSH Terms]
    OR "Birds"[MeSH Terms]
)
AND
(
    open_access[filter]
)
NOT
retracted publication[Publication Type]
"""


# --------------------------------------------------
# TERMINOLOGY DICTIONARIES
# --------------------------------------------------

SPECIES_TERMS = {
    "dog": [
        "dog", "dogs", "canine", "canines"
    ],
    "cat": [
        "cat", "cats", "feline", "felines"
    ],
    "horse": [
        "horse", "horses", "equine", "equidae"
    ],
    "cattle": [
        "cattle", "bovine", "cow", "cows"
    ],
    "sheep": [
        "sheep", "ovine"
    ],
    "goat": [
        "goat", "goats", "caprine"
    ],
    "pig": [
        "pig", "pigs", "swine", "porcine"
    ],
    "rabbit": [
        "rabbit", "rabbits", "lagomorph"
    ],
    "bird": [
        "bird", "birds", "avian"
    ],
}

BREED_TERMS = {
    "Cavalier King Charles Spaniel": [
        "cavalier king charles spaniel",
        "cavalier"
    ],
    "Golden Retriever": [
        "golden retriever"
    ],
    "Labrador Retriever": [
        "labrador retriever",
        "labrador"
    ],
    "German Shepherd": [
        "german shepherd"
    ],
    "Poodle": [
        "poodle"
    ],
    "Boxer": [
        "boxer"
    ],
    "Persian": [
        "persian cat"
    ],
    "Maine Coon": [
        "maine coon"
    ],
    "Siamese": [
        "siamese cat"
    ],
}

CONDITION_TERMS = {
    "myxomatous mitral valve disease": [
        "myxomatous mitral valve disease",
        "mmvd"
    ],
    "dilated cardiomyopathy": [
        "dilated cardiomyopathy",
        "dcm"
    ],
    "chronic kidney disease": [
        "chronic kidney disease",
        "ckd"
    ],
    "diabetes mellitus": [
        "diabetes mellitus"
    ],
    "lymphoma": [
        "lymphoma"
    ],
    "osteoarthritis": [
        "osteoarthritis"
    ],
    "parvovirus": [
        "parvovirus"
    ],
    "heart failure": [
        "heart failure",
        "congestive heart failure",
        "chf"
    ],
    "pulmonary hypertension": [
        "pulmonary hypertension"
    ],
    "epilepsy": [
        "epilepsy"
    ],
}

ABBREVIATIONS = {
    "mmvd": "myxomatous mitral valve disease",
    "dcm": "dilated cardiomyopathy",
    "ckd": "chronic kidney disease",
    "chf": "congestive heart failure",
    "cbc": "complete blood count",
    "bpm": "beats per minute",
    "hr": "heart rate",
    "rr": "respiratory rate",
    "bp": "blood pressure",
    "iv": "intravenous",
    "im": "intramuscular",
    "sc": "subcutaneous",
    "po": "per os oral administration",
    "sid": "once daily",
    "bid": "twice daily",
    "tid": "three times daily",
    "qid": "four times daily",
    "dx": "diagnosis",
    "tx": "treatment",
    "hx": "history",
    "px": "prognosis",
    "dob": "date of birth",
    "wbc": "white blood cell count",
    "rbc": "red blood cell count",
    "alt": "alanine aminotransferase",
    "ast": "aspartate aminotransferase",
    "alp": "alkaline phosphatase",
    "bun": "blood urea nitrogen",
}

# Keep this conservative. Never blindly expand
# ambiguous abbreviations in every context.


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# AWS S3 CLIENT
# --------------------------------------------------

s3 = boto3.client(
    "s3",
    region_name="us-east-1",
    config=Config(
        signature_version=UNSIGNED,
        retries={"max_attempts": 5}
    )
)


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def initialize_database():

    Path(DB_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            pmcid TEXT,
            version INTEGER,
            title TEXT,
            journal TEXT,
            publication_date TEXT,
            doi TEXT,
            license_code TEXT,
            species TEXT,
            breeds TEXT,
            conditions TEXT,
            source_url TEXT,
            is_retracted INTEGER DEFAULT 0,
            PRIMARY KEY (pmcid, version)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            pmcid TEXT,
            version INTEGER,
            section TEXT,
            chunk_index INTEGER,
            chunk_text TEXT,
            species TEXT,
            breeds TEXT,
            conditions TEXT,
            token_count INTEGER,
            UNIQUE (pmcid, version, section, chunk_index)
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_chunks_pmcid
        ON chunks(pmcid)
    """)

    conn.commit()

    return conn


# --------------------------------------------------
# PMC ESEARCH
# --------------------------------------------------

def search_pmc(query, max_articles):

    url = f"{EUTILS}/esearch.fcgi"

    # ESearch is capped at 10,000 results per query.
    # Keep each search below that limit.

    page_size = 500

    results = []

    retstart = 0

    while True:

        params = {
            "db": "pmc",
            "term": query,
            "retmode": "json",
            "retmax": page_size,
            "retstart": retstart,
            "tool": "veterinary_rag",
            "email": EMAIL,
        }

        response = requests.get(
            url,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        data = response.json()["esearchresult"]

        ids = data["idlist"]

        total = int(data["count"])

        results.extend(ids)

        logger.info(
            "ESearch: retrieved %d / %d",
            len(results),
            total
        )

        retstart += len(ids)

        if not ids:
            break

        if retstart >= total:
            break

        if max_articles and len(results) >= max_articles:
            results = results[:max_articles]
            break

        # ESearch cannot return more than 10,000
        # records for one query.
        if retstart >= 10000:
            logger.warning(
                "ESearch reached 10,000-result limit. "
                "Split the query by publication date "
                "or use the PMC inventory."
            )
            break

        time.sleep(REQUEST_DELAY)

    return results


# --------------------------------------------------
# JOURNAL FILTER
# --------------------------------------------------

def load_journal_list(path):

    path = Path(path)

    if not path.exists():
        return set()

    return {
        line.strip().lower()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    }


# --------------------------------------------------
# FIND ARTICLE VERSIONS ON S3
# --------------------------------------------------

def get_article_versions(pmcid):

    prefix = f"PMC{pmcid}."

    response = s3.list_objects_v2(
        Bucket=BUCKET,
        Prefix=prefix,
        Delimiter="/"
    )

    versions = []

    for item in response.get(
        "CommonPrefixes", []
    ):

        folder = item["Prefix"].rstrip("/")

        match = re.search(
            r"\.(\d+)$",
            folder
        )

        if match:
            versions.append(
                int(match.group(1))
            )

    return versions


# --------------------------------------------------
# DOWNLOAD ARTICLE XML + METADATA
# --------------------------------------------------

def download_article(pmcid, version):

    accession = f"PMC{pmcid}.{version}"

    output_dir = RAW_DIR / accession

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    xml_path = output_dir / f"{accession}.xml"

    json_path = output_dir / f"{accession}.json"

    xml_key = f"{accession}/{accession}.xml"

    json_key = (
        f"metadata/{accession}.json"
    )

    try:

        if not xml_path.exists():

            s3.download_file(
                BUCKET,
                xml_key,
                str(xml_path)
            )

        if not json_path.exists():

            s3.download_file(
                BUCKET,
                json_key,
                str(json_path)
            )

        with open(
            json_path,
            encoding="utf-8"
        ) as f:

            metadata = json.load(f)

        return xml_path, metadata

    except Exception as exc:

        logger.warning(
            "Download failed for %s: %s",
            accession,
            exc
        )

        return None, None


# --------------------------------------------------
# XML HELPERS
# --------------------------------------------------

def clean_text(element):

    if element is None:
        return ""

    text = " ".join(
        element.itertext()
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def get_first_text(root, xpath):

    values = root.xpath(xpath)

    if not values:
        return ""

    if isinstance(values[0], str):
        return values[0].strip()

    return clean_text(values[0])


# --------------------------------------------------
# JATS SECTION PARSING
# --------------------------------------------------

EXCLUDED_TAGS = {
    "ref-list",
    "ack",
    "fn-group",
    "glossary",
    "supplementary-material",
    "permissions",
    "notes",
}


def parse_sections(root):

    sections = []

    # Find article body.
    bodies = root.xpath(
        "//*[local-name()='body']"
    )

    if not bodies:
        return sections

    body = bodies[0]

    def walk(element, section_name="Body"):

        for child in element:

            tag = etree.QName(child).localname

            if tag in EXCLUDED_TAGS:
                continue

            if tag == "sec":

                heading = child.xpath(
                    "./*[local-name()='title']"
                )

                if heading:
                    current_section = clean_text(
                        heading[0]
                    )
                else:
                    current_section = section_name

                walk(child, current_section)

            elif tag == "p":

                text = clean_text(child)

                if text:
                    sections.append({
                        "section": section_name,
                        "text": text
                    })

            elif tag == "table-wrap":

                table_text = serialize_table(child)

                if table_text:
                    sections.append({
                        "section": section_name,
                        "text": table_text
                    })

            else:
                walk(child, section_name)

    walk(body)

    return sections


# --------------------------------------------------
# TABLE SERIALIZATION
# --------------------------------------------------

def serialize_table(table_wrap):

    rows = []

    caption = table_wrap.xpath(
        "./*[local-name()='caption']"
    )

    caption_text = (
        clean_text(caption[0])
        if caption else "Untitled table"
    )

    rows.append(
        f"Table: {caption_text}"
    )

    table_rows = table_wrap.xpath(
        ".//*[local-name()='tr']"
    )

    for row in table_rows:

        cells = row.xpath(
            "./*[local-name()='th' "
            "or local-name()='td']"
        )

        values = [
            clean_text(cell)
            for cell in cells
        ]

        values = [
            value for value in values
            if value
        ]

        if values:

            # Each row becomes a searchable
            # text record.

            rows.append(
                " | ".join(values)
            )

    return "\n".join(rows)


# --------------------------------------------------
# METADATA EXTRACTION
# --------------------------------------------------

def extract_article_metadata(root, metadata):

    title = get_first_text(
        root,
        "//*[local-name()='article-title']"
    )

    journal = get_first_text(
        root,
        "//*[local-name()='journal-title']"
    )

    doi = get_first_text(
        root,
        "//*[local-name()='article-id' "
        "and @pub-id-type='doi']"
    )

    date = get_first_text(
        root,
        "//*[local-name()='pub-date']"
    )

    return {
        "title": title or metadata.get("title", ""),
        "journal": journal,
        "doi": doi or metadata.get("doi", ""),
        "publication_date": date,
        "license_code": metadata.get(
            "license_code", ""
        ),
        "source_url": (
            "https://pmc.ncbi.nlm.nih.gov/"
            f"articles/{metadata.get('pmcid', '')}/"
        ),
        "is_retracted": int(
            bool(metadata.get("is_retracted"))
        )
    }


# --------------------------------------------------
# SPECIES / BREED / CONDITION EXTRACTION
# --------------------------------------------------

def compile_dictionary(dictionary):

    return {
        key: [
            re.compile(
                r"\b" + re.escape(term) + r"\b",
                re.IGNORECASE
            )
            for term in terms
        ]
        for key, terms in dictionary.items()
    }


SPECIES_PATTERNS = compile_dictionary(
    SPECIES_TERMS
)

BREED_PATTERNS = compile_dictionary(
    BREED_TERMS
)

CONDITION_PATTERNS = compile_dictionary(
    CONDITION_TERMS
)


def extract_terms(text, patterns):

    found = []

    for canonical, regexes in patterns.items():

        if any(
            pattern.search(text)
            for pattern in regexes
        ):
            found.append(canonical)

    return found


def extract_tags(text):

    return {
        "species": extract_terms(
            text,
            SPECIES_PATTERNS
        ),

        "breeds": extract_terms(
            text,
            BREED_PATTERNS
        ),

        "conditions": extract_terms(
            text,
            CONDITION_PATTERNS
        )
    }


# --------------------------------------------------
# ABBREVIATION EXPANSION
# --------------------------------------------------

def expand_abbreviations(text):

    for abbreviation, expansion in (
        ABBREVIATIONS.items()
    ):

        pattern = re.compile(
            r"\b" + re.escape(abbreviation)
            + r"\b",
            re.IGNORECASE
        )

        # Preserve original abbreviation
        # while adding its expansion.

        text = pattern.sub(
            lambda match: (
                match.group(0)
                + " (" + expansion + ")"
            ),
            text
        )

    return text


# --------------------------------------------------
# CHUNKING
# --------------------------------------------------

def chunk_text(
    text,
    chunk_size=512,
    overlap=50
):

    # This is a word-based approximation,
    # not an exact model-token count.

    words = text.split()

    if not words:
        return []

    step = chunk_size - overlap

    if step <= 0:
        raise ValueError(
            "Overlap must be smaller than chunk size"
        )

    chunks = []

    for start in range(
        0,
        len(words),
        step
    ):

        chunk = words[
            start:start + chunk_size
        ]

        if not chunk:
            continue

        chunks.append(
            " ".join(chunk)
        )

        if start + chunk_size >= len(words):
            break

    return chunks


# --------------------------------------------------
# COMPLETE ARTICLE PROCESSING
# --------------------------------------------------

def process_article(
    conn,
    pmcid,
    version,
    xml_path,
    metadata,
    journal_filter,
    chunk_size,
    overlap
):

    try:

        tree = etree.parse(
            str(xml_path)
        )

        root = tree.getroot()

        article_metadata = (
            extract_article_metadata(
                root,
                metadata
            )
        )

        journal = (
            article_metadata["journal"]
        )

        if (
            journal_filter
            and journal.lower() not in journal_filter
        ):
            logger.info(
                "Skipping journal: %s",
                journal
            )
            return 0

        if article_metadata["is_retracted"]:
            logger.info(
                "Skipping retracted article: %s",
                pmcid
            )
            return 0

        sections = parse_sections(root)

        all_text = " ".join(
            section["text"]
            for section in sections
        )

        article_tags = extract_tags(
            article_metadata["title"]
            + " "
            + all_text
        )

        # Store article metadata.

        conn.execute("""
            INSERT OR REPLACE INTO articles
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            f"PMC{pmcid}",
            version,
            article_metadata["title"],
            journal,
            article_metadata["publication_date"],
            article_metadata["doi"],
            article_metadata["license_code"],
            json.dumps(article_tags["species"]),
            json.dumps(article_tags["breeds"]),
            json.dumps(article_tags["conditions"]),
            article_metadata["source_url"],
            article_metadata["is_retracted"]
        ))

        inserted_chunks = 0

        for section in sections:

            expanded = expand_abbreviations(
                section["text"]
            )

            section_tags = extract_tags(
                expanded
            )

            chunks = chunk_text(
                expanded,
                chunk_size,
                overlap
            )

            for i, chunk in enumerate(chunks):

                conn.execute("""
                    INSERT OR IGNORE INTO chunks (
                        pmcid,
                        version,
                        section,
                        chunk_index,
                        chunk_text,
                        species,
                        breeds,
                        conditions,
                        token_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    f"PMC{pmcid}",
                    version,
                    section["section"],
                    i,
                    chunk,
                    json.dumps(
                        section_tags["species"]
                    ),
                    json.dumps(
                        section_tags["breeds"]
                    ),
                    json.dumps(
                        section_tags["conditions"]
                    ),
                    len(chunk.split())
                ))

                inserted_chunks += (
                    conn.execute(
                        "SELECT changes()"
                    ).fetchone()[0]
                )

        conn.commit()

        return inserted_chunks

    except Exception:

        logger.exception(
            "Failed processing PMC%s version %s",
            pmcid,
            version
        )

        conn.rollback()

        return 0


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-articles",
        type=int,
        default=500
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=50
    )

    parser.add_argument(
        "--journal-filter",
        action="store_true"
    )

    args = parser.parse_args()

    if args.max_articles < 0:
        parser.error(
            "--max-articles must be zero or positive"
        )

    if args.chunk_size <= args.overlap:
        parser.error(
            "--chunk-size must exceed --overlap"
        )

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = initialize_database()

    journals = (
        load_journal_list(
            "veterinary_journals.txt"
        )
        if args.journal_filter
        else set()
    )

    logger.info(
        "Searching PMC for veterinary articles..."
    )

    pmc_ids = search_pmc(
        VETERINARY_QUERY,
        args.max_articles
    )

    logger.info(
        "Found %d PMC records",
        len(pmc_ids)
    )

    total_chunks = 0
    total_articles = 0

    for pmcid in tqdm(
        pmc_ids,
        desc="Downloading and parsing"
    ):

        versions = get_article_versions(
            pmcid
        )

        if not versions:
            continue

        # Select the highest available version.
        # Version metadata should still be checked:
        # version number does not guarantee that
        # the article is the published version.

        version = max(versions)

        xml_path, metadata = download_article(
            pmcid,
            version
        )

        if xml_path is None:
            continue

        if metadata.get("is_retracted"):
            continue

        if not metadata.get("is_pmc_openaccess"):
            continue

        chunks = process_article(
            conn,
            pmcid,
            version,
            xml_path,
            metadata,
            journals,
            args.chunk_size,
            args.overlap
        )

        if chunks > 0:
            total_articles += 1
            total_chunks += chunks

        time.sleep(REQUEST_DELAY)

    # Final database statistics.

    article_count = conn.execute(
        "SELECT COUNT(*) FROM articles"
    ).fetchone()[0]

    chunk_count = conn.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()[0]

    logger.info("=" * 50)

    logger.info(
        "INGESTION COMPLETE"
    )

    logger.info(
        "Newly processed articles: %d",
        total_articles
    )

    logger.info(
        "Newly inserted chunks: %d",
        total_chunks
    )

    logger.info(
        "Total articles in database: %d",
        article_count
    )

    logger.info(
        "Total chunks in database: %d",
        chunk_count
    )

    logger.info("=" * 50)

    conn.close()


if __name__ == "__main__":
    main()
