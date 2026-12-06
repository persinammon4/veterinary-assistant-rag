"""
Rebuild section text from the chunk table and re-chunk it with new
settings, without re-downloading or re-parsing any articles.

Ingestion splits each section into word windows of `chunk_size` words
that overlap by `overlap` words (ingestion/ingest_pmc.py: chunk_text), so
the original section text is chunk 0 followed by every later chunk minus
its first `overlap` words.
"""

import hashlib
import sqlite3
from collections import defaultdict

from ingestion.ingest_pmc import chunk_text


DATABASE_URL = "data/veterinary_pmc.db"

# Overlap that was used when the database was built.
SOURCE_OVERLAP = 50

SECTION_FIELDS = (
    "pmcid", "version", "section", "species", "breeds", "conditions",
    "title", "journal", "publication_date", "article_type", "doi",
    "source_url",
)


def load_sections(db_path=DATABASE_URL, source_overlap=SOURCE_OVERLAP):
    """
    Return one dict per (article, section) with the full section text.

    Raises if consecutive stored chunks do not share `source_overlap`
    words, which would mean the database was built with other settings.
    """

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute("""
            SELECT
                c.pmcid, c.version, c.section, c.chunk_index,
                c.chunk_text, c.species, c.breeds, c.conditions,
                a.title, a.journal, a.publication_date,
                a.article_type, a.doi, a.source_url
            FROM chunks c
            LEFT JOIN articles a
                ON c.pmcid = a.pmcid AND c.version = a.version
            WHERE c.chunk_text IS NOT NULL
            ORDER BY c.pmcid, c.version, c.section, c.chunk_index
        """).fetchall()
    finally:
        conn.close()

    grouped = defaultdict(list)

    for row in rows:
        grouped[(row["pmcid"], row["version"], row["section"])].append(row)

    sections = []
    mismatches = 0

    for group in grouped.values():

        words = group[0]["chunk_text"].split()

        for previous, current in zip(group, group[1:]):

            previous_words = previous["chunk_text"].split()
            current_words = current["chunk_text"].split()

            if previous_words[-source_overlap:] != current_words[:source_overlap]:
                mismatches += 1

            words.extend(current_words[source_overlap:])

        section = {field: group[0][field] for field in SECTION_FIELDS}
        section["text"] = " ".join(words)
        sections.append(section)

    if mismatches:
        raise ValueError(
            f"{mismatches} consecutive chunk pairs do not overlap by "
            f"{source_overlap} words; set source_overlap to the value "
            "used at ingestion."
        )

    return sections


def rechunk(sections, chunk_size, overlap):
    """
    Split sections into new chunks. Chunk IDs are positions in the
    returned list, so they only mean something within one configuration.
    """

    chunks = []

    for section in sections:

        for chunk_index, text in enumerate(
            chunk_text(section["text"], chunk_size, overlap)
        ):

            chunk = {
                field: section[field]
                for field in SECTION_FIELDS
            }

            chunk.update({
                "chunk_id": len(chunks),
                "chunk_index": chunk_index,
                "chunk_text": text,
                "token_count": len(text.split()),
            })

            chunks.append(chunk)

    return chunks


def corpus_fingerprint(chunks):
    """Short hash identifying a chunked corpus, for embedding caches."""

    digest = hashlib.sha1()

    for chunk in chunks:
        digest.update(chunk["pmcid"].encode())
        digest.update(chunk["chunk_text"].encode())

    return digest.hexdigest()[:12]
