from dataclasses import dataclass

from psycopg.rows import dict_row

from knowledgehub.config import (
    KEYWORD_TOP_K,
    MAX_KEYWORD_RANK,
    MIN_COSINE_SIMILARITY,
    RESULT_TOP_K,
    RRF_K,
    VECTOR_TOP_K,
)
from knowledgehub.db import connect, execute
from knowledgehub.embed import embed_texts
from knowledgehub.rewrite import rewrite_question

VECTOR_QUERY = """
SELECT c.id::text AS chunk_id,
       d.filename,
       c.page,
       c.text,
       1 - (c.embedding <=> %s::vector) AS cosine
FROM chunks AS c
JOIN documents AS d ON d.id = c.document_id
ORDER BY c.embedding <=> %s::vector
LIMIT %s
"""

KEYWORD_QUERY = """
SELECT c.id::text AS chunk_id,
       d.filename,
       c.page,
       c.text
FROM chunks AS c
JOIN documents AS d ON d.id = c.document_id
WHERE c.tsv @@ plainto_tsquery('english', %s)
ORDER BY ts_rank(c.tsv, plainto_tsquery('english', %s)) DESC
LIMIT %s
"""


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    filename: str
    page: int | None
    text: str


@dataclass(frozen=True)
class SearchResult:
    passages: list[Passage]
    refused: bool


def search(question: str) -> SearchResult:
    queries = [question]
    rewritten = rewrite_question(question)
    if rewritten and rewritten.casefold() != " ".join(question.split()).casefold():
        queries.append(rewritten)

    embeddings = embed_texts(queries)
    with connect() as connection:
        connection.row_factory = dict_row
        found = [
            _lookup(connection, text, embedding)
            for text, embedding in zip(queries, embeddings)
        ]

    best_cosine = None
    has_keyword = False
    scores: dict[str, float] = {}
    passages: dict[str, Passage] = {}
    for vector_rows, keyword_rows in found:
        if vector_rows:
            cosine = float(vector_rows[0]["cosine"])
            best_cosine = cosine if best_cosine is None else max(best_cosine, cosine)
        if keyword_rows:
            has_keyword = True
        _add_ranks(vector_rows, scores, passages)
        _add_ranks(keyword_rows, scores, passages)

    best_keyword_rank = 1 if has_keyword else None
    refused = (best_cosine is None or best_cosine < MIN_COSINE_SIMILARITY) and (
        best_keyword_rank is None or best_keyword_rank > MAX_KEYWORD_RANK
    )
    ordered = sorted(scores, key=scores.get, reverse=True)[:RESULT_TOP_K]
    return SearchResult(
        passages=[passages[chunk_id] for chunk_id in ordered],
        refused=refused,
    )


def _lookup(connection, question: str, embedding: list[float]) -> tuple[list, list]:
    vector_rows = execute(
        connection,
        VECTOR_QUERY,
        (embedding, embedding, VECTOR_TOP_K),
    ).fetchall()
    keyword_rows = execute(
        connection,
        KEYWORD_QUERY,
        (question, question, KEYWORD_TOP_K),
    ).fetchall()
    return vector_rows, keyword_rows


def _add_ranks(
    rows: list, scores: dict[str, float], passages: dict[str, Passage]
) -> None:
    for rank, row in enumerate(rows, start=1):
        chunk_id = row["chunk_id"]
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
        passages.setdefault(chunk_id, _passage(row))


def _passage(row: dict) -> Passage:
    return Passage(
        chunk_id=row["chunk_id"],
        filename=row["filename"],
        page=row["page"],
        text=row["text"],
    )
