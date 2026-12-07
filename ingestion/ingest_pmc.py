
"""
PMC Veterinary Literature Ingestion Pipeline

Downloads PMC Open Access veterinary articles, parses JATS XML,
extracts metadata, performs quality control, enriches text with
veterinary terminology, and stores section-aware chunks in SQLite.

Requirements:
    pip install requests boto3 lxml tqdm

Usage:
    python ingest_pmc.py --max-articles 500

    python ingest_pmc.py --max-articles 5000 \
        --chunk-size 512 --overlap 50

    python ingest_pmc.py --max-articles 0

    python ingest_pmc.py --max-articles 1000 \
        --journal-filter

    python ingest_pmc.py --max-articles 500 \
        --include-human-uncertain

Notes:
    - Uses the PMC Open Access S3 bucket.
    - Preserves the S3 key layout assumed by the original script.
    - Uses word-based chunking; replace with your embedding
      model's tokenizer for production retrieval.
"""

import argparse
import hashlib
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

import numpy as np

from sentence_transformers import SentenceTransformer
from datetime import date, datetime, timedelta

embedding_model = None




# ==================================================
# CONFIGURATION
# ==================================================

BUCKET = "pmc-oa-opendata"

EUTILS = (
    "https://eutils.ncbi.nlm.nih.gov/"
    "entrez/eutils"
)

DB_PATH = "data/veterinary_pmc.db"

RAW_DIR = Path("data/raw")

EMAIL = "your_email@example.com"

REQUEST_DELAY = 0.35

USER_AGENT = "VeterinaryRAG/1.0"

PAGE_SIZE = 500

# This query identifies candidate veterinary articles.
# It does not guarantee that every article studies animals.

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
open_access[filter]
NOT
retracted publication[Publication Type]
"""

HUMAN_TERMS = [
    "human subjects",
    "human patients",
    "human participants",
    "clinical trial in humans",
    "human volunteers",
    "patients with human",
]

# Used only as a conservative screening heuristic.
# Articles with ambiguous evidence are retained by default.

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
        "cavalier king charles spaniel"
    ],
    "Golden Retriever": [
        "golden retriever"
    ],
    "Labrador Retriever": [
        "labrador retriever", "labrador"
    ],
    "German Shepherd": [
        "german shepherd"
    ],
    "Poodle": ["poodle"],
    "Boxer": ["boxer"],
    "Persian": ["persian cat"],
    "Maine Coon": ["maine coon"],
    "Siamese": ["siamese cat"],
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
    "lymphoma": ["lymphoma"],
    "osteoarthritis": ["osteoarthritis"],
    "parvovirus": ["parvovirus"],
    "heart failure": [
        "heart failure",
        "congestive heart failure",
        "chf"
    ],
    "pulmonary hypertension": [
        "pulmonary hypertension"
    ],
    "epilepsy": ["epilepsy"],
}

# Only expand relatively specific abbreviations.
# Ambiguous terms such as BP, HR, IV, and IM are omitted.

ABBREVIATIONS = {
    "mmvd": "myxomatous mitral valve disease",
    "dcm": "dilated cardiomyopathy",
    "ckd": "chronic kidney disease",
    "chf": "congestive heart failure",
    "cbc": "complete blood count",
    "wbc": "white blood cell count",
    "rbc": "red blood cell count",
    "bun": "blood urea nitrogen",
    "alp": "alkaline phosphatase",
    "sid": "once daily",
    "bid": "twice daily",
    "tid": "three times daily",
    "qid": "four times daily",
}

RETRACTED_TERMS = [
    "retracted publication",
    "retraction notice",
]

ARTICLE_TYPE_TERMS = {
    "guideline": [
        "guideline",
        "consensus statement",
        "clinical practice recommendation",
        "practice guideline",
    ],
    "systematic_review": [
        "systematic review",
        "meta-analysis",
    ],
    "review": [
        "review",
        "literature review",
    ],
    "case_report": [
        "case report",
        "case series",
    ],
    "research": [
        "original research",
        "research article",
    ],
}


# ==================================================
# LOGGING
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)


# ==================================================
# HTTP AND S3 CLIENTS
# ==================================================

session = requests.Session()

session.headers.update({
    "User-Agent": USER_AGENT
})

s3 = boto3.client(
    "s3",
    region_name="us-east-1",
    config=Config(
        signature_version=UNSIGNED,
        retries={
            "max_attempts": 5,
            "mode": "standard"
        }
    )
)


# ==================================================
# TERMINOLOGY COMPILATION
# ==================================================

def compile_dictionary(dictionary):

    return {
        canonical: [
            re.compile(
                r"\b" + re.escape(term) + r"\b",
                re.IGNORECASE
            )
            for term in terms
        ]
        for canonical, terms in dictionary.items()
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


# ==================================================
# DATABASE
# ==================================================

def initialize_database(db_path):

    Path(db_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")

    conn.execute("PRAGMA journal_mode = WAL")

    conn.execute("PRAGMA busy_timeout = 5000")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS articles (

            pmcid TEXT,
            version INTEGER,

            title TEXT,
            journal TEXT,
            publication_date TEXT,
            doi TEXT,

            license_code TEXT,
            article_type TEXT,

            species TEXT,
            breeds TEXT,
            conditions TEXT,

            source_url TEXT,

            is_retracted INTEGER DEFAULT 0,
            human_only INTEGER DEFAULT 0,

            content_hash TEXT,

            PRIMARY KEY (pmcid, version)
        );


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

            word_count INTEGER,

            UNIQUE (
                pmcid,
                version,
                section,
                chunk_index
            ),

            FOREIGN KEY (pmcid, version)
                REFERENCES articles(pmcid, version)
                ON DELETE CASCADE
        );


        CREATE INDEX IF NOT EXISTS idx_chunks_pmcid
        ON chunks(pmcid);


        CREATE INDEX IF NOT EXISTS idx_chunks_section
        ON chunks(section);


        CREATE INDEX IF NOT EXISTS idx_articles_doi
        ON articles(doi);


        CREATE INDEX IF NOT EXISTS idx_articles_type
        ON articles(article_type);


        CREATE INDEX IF NOT EXISTS idx_articles_hash
        ON articles(content_hash);
    """)

    conn.commit()

    return conn


# ==================================================
# PMC ARTICLE DISCOVERY
# ==================================================

def normalize_publication_date(pub_date):
    formats = [
        "%Y %b %d",  # 2025 Mar 28
        "%Y %b",     # 2025 Mar
        "%Y",        # 2025
        "%Y/%m/%d",  # 2025/03/28
        "%Y-%m-%d", # 2025-03-28
    ]

    for fmt in formats:
        try:
            parsed_date = datetime.strptime(pub_date.strip(), fmt)
            return parsed_date.strftime("%Y/%m/%d")
        except ValueError:
            continue

    raise ValueError(f"Unrecognized publication date: {pub_date}")

def search_pmc_helper(query, start_date, end_date):
    url = f"{EUTILS}/esearch.fcgi"
    params = {
        "db": "pmc",
        "term": (
            f'({query}) AND '
            f'("{start_date}"[PDAT] : "{end_date}"[PDAT])'
        ),
        "retmode": "json",
        "retmax": 10000,
        "sort": "pub_date",
        "tool": "veterinary_rag",
        "email": EMAIL,
    }

    response = session.get(url, params=params, timeout=60)
    response.raise_for_status()

    data = response.json()["esearchresult"]
    ids = data["idlist"]

    if not ids:
        return [], None

    last_date = normalize_publication_date(get_publication_date(ids[-1]))

    logger.info(
        "Retrieved %d IDs between %s and %s. Last publication date: %s",
        len(ids),
        start_date,
        end_date,
        last_date,
    )

    return ids, last_date



def search_pmc(query, max_articles):
    results = []
    seen_ids = set()

    start_date = "1900/01/01"
    end_date = date.today().strftime("%Y/%m/%d")

    while True:
        try:
            result_ids, last_date = search_pmc_helper(
                query,
                start_date,
                end_date
            )

            if not result_ids or not last_date:
                break

            # Add only IDs we haven't already retrieved.
            for pmcid in result_ids:
                if pmcid not in seen_ids:
                    results.append(pmcid)
                    seen_ids.add(pmcid)

            if max_articles > 0 and len(results) >= max_articles:
                results = results[:max_articles]
                break

            # Move the search window backward.
            next_end_date = (
                datetime.strptime(last_date, "%Y/%m/%d").date()
                - timedelta(days=1)
            )

            if next_end_date < date(1900, 1, 1):
                break

            end_date = next_end_date.strftime("%Y/%m/%d")
        except Exception as e:
            logger.exception("Error during PMC search: %s", e)
            return results

    return results

# ==================================================
# JOURNAL FILTER
# ==================================================

def load_journal_list(path):

    path = Path(path)

    if not path.exists():
        logger.warning(
            "Journal list not found: %s",
            path
        )
        return set()

    return {
        line.strip().casefold()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
        and not line.strip().startswith("#")
    }


# ==================================================
# ARTICLE VERSION DISCOVERY
# ==================================================

def get_article_versions(pmcid):

    prefix = f"PMC{pmcid}."

    paginator = s3.get_paginator(
        "list_objects_v2"
    )

    versions = []

    for page in paginator.paginate(
        Bucket=BUCKET,
        Prefix=prefix,
        Delimiter="/"
    ):

        for item in page.get(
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

    return sorted(set(versions))


# ==================================================
# ARTICLE DOWNLOADING
# ==================================================

def download_article(pmcid, version):

    accession = f"PMC{pmcid}.{version}"

    output_dir = RAW_DIR / accession

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    xml_path = (
        output_dir / f"{accession}.xml"
    )

    json_path = (
        output_dir / f"{accession}.json"
    )

    xml_key = f"{accession}/{accession}.xml"

    json_key = f"metadata/{accession}.json"

    try:

        if not xml_path.exists():

            s3.download_file(
                BUCKET,
                xml_key,
                str(xml_path)
            )

        metadata = {}

        if not json_path.exists():

            try:
                s3.download_file(
                    BUCKET,
                    json_key,
                    str(json_path)
                )
            except Exception as exc:
                logger.warning(
                    "Metadata download failed for %s: %s",
                    accession,
                    exc
                )

        if json_path.exists():

            with open(
                json_path,
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

        return xml_path, metadata

    except Exception as exc:

        logger.warning(
            "Article download failed: %s: %s",
            accession,
            exc
        )

        return None, None


# ==================================================
# XML HELPERS
# ==================================================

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


def get_date(root):

    # Prefer electronic publication date, then
    # print publication date, then any pub-date.

    for date_type in [
        "epub",
        "ppub",
        None
    ]:

        if date_type:

            xpath = (
                "//*[local-name()='pub-date' "
                f"and @pub-type='{date_type}']"
            )

        else:

            xpath = "//*[local-name()='pub-date']"

        dates = root.xpath(xpath)

        if not dates:
            continue

        date = dates[0]

        year = get_first_text(
            date,
            "./*[local-name()='year']"
        )

        month = get_first_text(
            date,
            "./*[local-name()='month']"
        )

        day = get_first_text(
            date,
            "./*[local-name()='day']"
        )

        if year:

            parts = [year]

            if month:
                parts.append(month.zfill(2))

            if day:
                parts.append(day.zfill(2))

            return "-".join(parts)

    return ""


# ==================================================
# JATS SECTION PARSING
# ==================================================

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

    bodies = root.xpath(
        "//*[local-name()='body']"
    )

    if not bodies:
        return []

    body = bodies[0]

    # Group paragraphs belonging to the same
    # hierarchical section. This also prevents
    # chunk-index collisions between paragraphs.

    section_content = defaultdict(list)

    def walk(element, section_path):

        for child in element:

            tag = etree.QName(child).localname

            if tag in EXCLUDED_TAGS:
                continue

            if tag == "sec":

                heading = child.xpath(
                    "./*[local-name()='title']"
                )

                if heading:

                    heading_text = clean_text(
                        heading[0]
                    )

                    current_path = (
                        section_path + [heading_text]
                    )

                else:

                    current_path = section_path

                walk(child, current_path)

            elif tag == "p":

                text = clean_text(child)

                if text:

                    section_name = (
                        " > ".join(section_path)
                        if section_path
                        else "Body"
                    )

                    section_content[
                        section_name
                    ].append(text)

            elif tag == "table-wrap":

                text = serialize_table(child)

                if text:

                    section_name = (
                        " > ".join(section_path)
                        if section_path
                        else "Body"
                    )

                    section_content[
                        section_name
                    ].append(text)

            else:

                walk(child, section_path)

    walk(body, ["Body"])

    return [
        {
            "section": section,
            "text": paragraphs
        }
        for section, paragraphs in section_content.items()
    ]


# ==================================================
# TABLE SERIALIZATION
# ==================================================

def serialize_table(table_wrap):

    caption = table_wrap.xpath(
        "./*[local-name()='caption']"
    )

    caption_text = (
        clean_text(caption[0])
        if caption
        else "Untitled table"
    )

    output = [
        f"Table: {caption_text}"
    ]

    for table in table_wrap.xpath(
        ".//*[local-name()='table']"
    ):

        rows = table.xpath(
            ".//*[local-name()='tr']"
        )

        headers = []

        for row in rows:

            cells = row.xpath(
                "./*[local-name()='th' "
                "or local-name()='td']"
            )

            values = [
                clean_text(cell)
                for cell in cells
            ]

            if not values:
                continue

            if not any(values):
                continue

            is_header = all(
                etree.QName(cell).localname == "th"
                for cell in cells
            )

            if is_header:

                headers = values

                continue

            if headers and len(headers) == len(values):

                formatted = [
                    f"{header}: {value}"
                    for header, value
                    in zip(headers, values)
                    if value
                ]

                output.append(
                    " | ".join(formatted)
                )

            else:

                output.append(
                    " | ".join(values)
                )

    return "\n".join(output)


# ==================================================
# ABSTRACT EXTRACTION
# ==================================================

def extract_abstract(root):

    abstracts = root.xpath(
        "//*[local-name()='abstract']"
    )

    if not abstracts:
        return ""

    return "\n".join(
        clean_text(abstract)
        for abstract in abstracts
        if clean_text(abstract)
    )


# ==================================================
# ARTICLE METADATA
# ==================================================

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

    publication_date = get_date(root)

    # Capture JATS publication type information.

    article_types = root.xpath(
        "//*[local-name()='article-categories']"
        "//*[local-name()='subject']"
    )

    publication_types = [
        clean_text(item)
        for item in article_types
        if clean_text(item)
    ]

    metadata_text = " ".join(
        publication_types
    ).lower()

    if not metadata_text:

        metadata_text = " ".join(
            root.xpath(
                "//*[local-name()='article-meta']"
                "//*[local-name()='kwd']/text()"
            )
        ).lower()

    article_type = classify_article_type(
        metadata_text + " " + title
    )

    pmcid = metadata.get(
        "pmcid",
        ""
    )

    return {
        "title": (
            title
            or metadata.get("title", "")
        ),

        "journal": journal,

        "doi": (
            doi
            or metadata.get("doi", "")
        ),

        "publication_date": (
            publication_date
            or metadata.get("pub_date", "")
        ),

        "license_code": metadata.get(
            "license_code", ""
        ),

        "article_type": article_type,

        "source_url": (
            "https://pmc.ncbi.nlm.nih.gov/"
            f"articles/{pmcid}/"
        ),

        "is_retracted": int(
            bool(metadata.get("is_retracted"))
        ),

        "publication_types": publication_types
    }


def classify_article_type(text):

    text = text.casefold()

    for article_type, terms in ARTICLE_TYPE_TERMS.items():

        if any(
            term in text
            for term in terms
        ):
            return article_type

    return "other"


# ==================================================
# RETRACTION FILTERING
# ==================================================

def is_retracted(root, metadata):

    if metadata.get("is_retracted"):
        return True

    publication_types = root.xpath(
        "//*[local-name()='publication-type']/text()"
    )

    publication_text = " ".join(
        publication_types
    ).casefold()

    if "retracted" in publication_text:
        return True

    title = get_first_text(
        root,
        "//*[local-name()='article-title']"
    ).casefold()

    return any(
        term in title
        for term in RETRACTED_TERMS
    )


# ==================================================
# HUMAN-ONLY SCREENING
# ==================================================

def screen_human_article(
    title,
    abstract,
    body_text,
    article_tags
):

    text = (
        title + " " + abstract
    ).casefold()

    # Veterinary species evidence is a reason
    # to retain an article, even if humans appear.

    if article_tags["species"]:
        return False

    explicit_human_evidence = any(
        term in text
        for term in HUMAN_TERMS
    )

    if explicit_human_evidence:
        return True

    # Do not reject articles based solely on
    # generic references to humans.

    return False


# ==================================================
# ABBREVIATION EXPANSION
# ==================================================

def expand_abbreviations(text):

    for abbreviation, expansion in ABBREVIATIONS.items():

        pattern = re.compile(
            r"\b" + re.escape(abbreviation)
            + r"\b",
            re.IGNORECASE
        )

        text = pattern.sub(
            lambda match: (
                match.group(0)
                + " (" + expansion + ")"
            ),
            text
        )

    return text


# ==================================================
# ARTICLE CONTENT HASH
# ==================================================

def calculate_content_hash(text):

    normalized = re.sub(
        r"\s+",
        " ",
        text.casefold()
    ).strip()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# method for handling over 10,000 by starting off at pmcid where left off
def get_publication_date(pmcid):
    response = session.get(
        f"{EUTILS}/esummary.fcgi",
        params={
            "db": "pmc",
            "id": pmcid,
            "retmode": "json",
            "tool": "veterinary_rag",
            "email": EMAIL,
        },
        timeout=60,
    )

    response.raise_for_status()

    data = response.json()["result"]
    uid = data["uids"][0]

    return data[uid]["pubdate"]

# ==================================================
# CHUNKING
# ==================================================



def calculate_variable_chunks(
    paragraphs,
    similarity_threshold=0.65,
    min_chunk_size=100,
    overlap=5,
    split=5
):
    chunks = []

    for paragraph in paragraphs:

        sentences = re.split(
            r'(?<=[.!?])\s+',
            paragraph.strip()
        )

        sentences = [
            s.strip() for s in sentences if s.strip()
        ]

        if not sentences:
            continue

        embeddings = embedding_model.encode(
            sentences,
            normalize_embeddings=True
        )

        max_chunk_size = max(
            min_chunk_size,
            int(sum(len(s.split()) for s in sentences) / split)
        )

        current_chunk = []
        word_count = 0

        for i, sentence in enumerate(sentences):

            sentence_words = len(sentence.split())

            similarity = (
                float(np.dot(embeddings[i - 1], embeddings[i]))
                if i > 0 else 1.0
            )

            should_split = (
                current_chunk
                and word_count >= min_chunk_size
                and (
                    similarity < similarity_threshold
                    or word_count + sentence_words > max_chunk_size
                )
            )

            if should_split:

                chunks.append(" ".join(current_chunk))

                current_chunk = (
                    current_chunk[-overlap:]
                    if overlap > 0 else []
                )

                word_count = sum(
                    len(s.split()) for s in current_chunk
                )

            current_chunk.append(sentence)
            word_count += sentence_words

        if current_chunk:
            chunks.append(" ".join(current_chunk))

    return chunks


def chunk_text(
    text,
    chunk_size=512,
    overlap=50
):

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


# ==================================================
# ARTICLE PROCESSING
# ==================================================

def process_article(
    conn,
    pmcid,
    version,
    xml_path,
    metadata,
    journal_filter,
    chunk_size,
    overlap,
    include_human_uncertain=False,
    variable_length=False
):

    try:

        parser = etree.XMLParser(
            recover=True,
            resolve_entities=False,
            no_network=True,
            huge_tree=False
        )

        tree = etree.parse(
            str(xml_path),
            parser
        )

        root = tree.getroot()

        article_metadata = (
            extract_article_metadata(
                root,
                metadata
            )
        )

        journal = article_metadata["journal"]

        # Journal filtering.

        if (
            journal_filter
            and journal.casefold() not in journal_filter
        ):

            logger.info(
                "Skipping journal: %s",
                journal
            )

            return 0

        # Retraction filtering.

        if is_retracted(root, metadata):

            logger.info(
                "Skipping retracted article: %s",
                pmcid
            )

            return 0

        # Extract abstract and sections.

        abstract = extract_abstract(root)

        sections = parse_sections(root) # a list in text

        if not sections:

            logger.warning(
                "No body sections found: %s",
                pmcid
            )

            return 0

        all_text = " ".join(
            " ".join(section["text"])
            for section in sections
        )
        # Extract article-level tags.

        article_text = (
            article_metadata["title"]
            + " "
            + abstract
            + " "
            + all_text
        )

        article_tags = extract_tags(
            article_text
        )

        # Human-only filtering.

        human_only = screen_human_article(
            article_metadata["title"],
            abstract,
            all_text,
            article_tags
        )

        if human_only and not include_human_uncertain:

            logger.info(
                "Skipping likely human-only article: %s",
                pmcid
            )

            return 0

        # Content hash for exact duplicate detection.

        content_hash = calculate_content_hash(
            article_text
        )

        duplicate = conn.execute(
            """
            SELECT pmcid, version
            FROM articles
            WHERE content_hash = ?
              AND NOT (pmcid = ? AND version = ?)
            LIMIT 1
            """,
            (
                content_hash,
                f"PMC{pmcid}",
                version
            )
        ).fetchone()

        if duplicate:

            logger.info(
                "Skipping exact duplicate PMC%s; "
                "matches %s version %s",
                pmcid,
                duplicate[0],
                duplicate[1]
            )

            return 0

        # Begin article transaction.

        conn.execute("BEGIN")

        # Remove existing records for this exact
        # article version before re-ingestion.

        conn.execute(
            """
            DELETE FROM chunks
            WHERE pmcid = ? AND version = ?
            """,
            (f"PMC{pmcid}", version)
        )

        conn.execute(
            """
            DELETE FROM articles
            WHERE pmcid = ? AND version = ?
            """,
            (f"PMC{pmcid}", version)
        )

        # Insert article metadata.

        conn.execute(
            """
            INSERT INTO articles (
                pmcid,
                version,
                title,
                journal,
                publication_date,
                doi,
                license_code,
                article_type,
                species,
                breeds,
                conditions,
                source_url,
                is_retracted,
                human_only,
                content_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"PMC{pmcid}",
                version,
                article_metadata["title"],
                journal,
                article_metadata["publication_date"],
                article_metadata["doi"],
                article_metadata["license_code"],
                article_metadata["article_type"],
                json.dumps(article_tags["species"]),
                json.dumps(article_tags["breeds"]),
                json.dumps(article_tags["conditions"]),
                article_metadata["source_url"],
                article_metadata["is_retracted"],
                int(human_only),
                content_hash
            )
        )

        inserted_chunks = 0

        # Process each section separately.

        for section in sections:

            expanded = [expand_abbreviations(paragraph) for paragraph in section["text"]]
            expanded_concat = " ".join(expanded)
            section_tags = extract_tags(
                expanded_concat
            )

            if variable_length:
                chunks = calculate_variable_chunks(
                    expanded,                    
                )
            else:
                chunks = chunk_text(
                    expanded_concat,
                    chunk_size,
                    overlap
                )

            for index, chunk in enumerate(chunks):

                cursor = conn.execute(
                    """
                    INSERT INTO chunks (
                        pmcid,
                        version,
                        section,
                        chunk_index,
                        chunk_text,
                        species,
                        breeds,
                        conditions,
                        word_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"PMC{pmcid}",
                        version,
                        section["section"],
                        index,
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
                    )
                )

                inserted_chunks += cursor.rowcount

        conn.commit()

        logger.info(
            "Processed PMC%s: %d chunks",
            pmcid,
            inserted_chunks
        )

        return inserted_chunks

    except Exception:

        conn.rollback()

        logger.exception(
            "Failed processing PMC%s version %s",
            pmcid,
            version
        )

        return 0


# ==================================================
# DATABASE STATISTICS
# ==================================================

def print_statistics_dbpath(db_path):

    conn = sqlite3.connect(db_path)

    article_count = conn.execute(
        "SELECT COUNT(*) FROM articles"
    ).fetchone()[0]

    chunk_count = conn.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()[0]

    type_counts = conn.execute(
        """
        SELECT article_type, COUNT(*)
        FROM articles
        GROUP BY article_type
        ORDER BY COUNT(*) DESC
        """
    ).fetchall()

    species_counts = conn.execute("""
        SELECT j.value, COUNT(*)
        FROM articles AS a,
            json_each(a.species) AS j
        GROUP BY j.value
        ORDER BY COUNT(*) DESC
    """).fetchall()

    logger.info("=" * 55)

    logger.info("INGESTION COMPLETE")

    logger.info(
        "Total articles: %d",
        article_count
    )

    logger.info(
        "Total chunks: %d",
        chunk_count
    )

    logger.info("ARTICLE TYPES:")

    for article_type, count in type_counts:

        logger.info(
            "  %s: %d",
            article_type,
            count
        )

    logger.info("ARTICLE SPECIES TAGS:")

    for species, count in species_counts:

        logger.info(
            "  %s: %d",
            species,
            count
        )

    logger.info("=" * 55)


def print_statistics(conn):

    article_count = conn.execute(
        "SELECT COUNT(*) FROM articles"
    ).fetchone()[0]

    chunk_count = conn.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()[0]

    type_counts = conn.execute(
        """
        SELECT article_type, COUNT(*)
        FROM articles
        GROUP BY article_type
        ORDER BY COUNT(*) DESC
        """
    ).fetchall()

    species_counts = conn.execute("""
        SELECT j.value, COUNT(*)
        FROM articles AS a,
            json_each(a.species) AS j
        GROUP BY j.value
        ORDER BY COUNT(*) DESC
    """).fetchall()

    logger.info("=" * 55)

    logger.info("INGESTION COMPLETE")

    logger.info(
        "Total articles: %d",
        article_count
    )

    logger.info(
        "Total chunks: %d",
        chunk_count
    )

    logger.info("ARTICLE TYPES:")

    for article_type, count in type_counts:

        logger.info(
            "  %s: %d",
            article_type,
            count
        )

    logger.info("ARTICLE SPECIES TAGS:")

    for species, count in species_counts:

        logger.info(
            "  %s: %d",
            species,
            count
        )

    logger.info("=" * 55)


# ==================================================
# MAIN PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "PMC veterinary literature ingestion pipeline"
        )
    )

    parser.add_argument(
        "--max-articles",
        type=int,
        default=500
    )

    parser.add_argument(
        "--variable-length-chunks",
        action="store_true",
        help="Enable semantic variable-length chunking"
    )

    parser.add_argument(
        "--db-path",
        type=str,
        default=DB_PATH,
        help="Path to the SQLite database"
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

    parser.add_argument(
        "--include-human-uncertain",
        action="store_true",
        help=(
            "Retain articles flagged as potentially "
            "human-only instead of filtering them"
        )
    )

    args = parser.parse_args()

    global embedding_model

    if args.variable_length_chunks:
        logger.info("Loading embedding model for adaptive chunking...")

        embedding_model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5"
        )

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

    conn = initialize_database(args.db_path)

    journals = (
        load_journal_list(
            "veterinary_journals.txt"
        )
        if args.journal_filter
        else set()
    )

    logger.info(
        "Searching PMC for veterinary literature..."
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

    failed_downloads = 0

    for pmcid in tqdm(
        pmc_ids,
        desc="Ingesting articles"
    ):

        versions = get_article_versions(
            pmcid
        )

        if not versions:
            continue

        # Use highest available version.
        version = max(versions)

        xml_path, metadata = download_article(
            pmcid,
            version
        )

        if xml_path is None:

            failed_downloads += 1

            continue

        # Confirm Open Access eligibility.

        if not metadata.get(
            "is_pmc_openaccess", False
        ):

            logger.info(
                "Skipping non-open-access article: %s",
                pmcid
            )

            continue

        chunks = process_article(
            conn=conn,
            pmcid=pmcid,
            version=version,
            xml_path=xml_path,
            metadata=metadata,
            journal_filter=journals,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            include_human_uncertain=(
                args.include_human_uncertain
            ), variable_length=args.variable_length_chunks
        )

        if chunks > 0:

            total_articles += 1

            total_chunks += chunks

        time.sleep(REQUEST_DELAY)

    logger.info(
        "Newly processed articles: %d",
        total_articles
    )

    logger.info(
        "Newly inserted chunks: %d",
        total_chunks
    )

    logger.info(
        "Failed downloads: %d",
        failed_downloads
    )

    print_statistics(conn)

    conn.close()


if __name__ == "__main__":
    main()

