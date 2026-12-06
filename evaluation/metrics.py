"""
Retrieval metrics for the veterinary question set.

Relevance is judged at the article level: a retrieved chunk counts as
relevant when its PMCID is one of the question's `gold_pmcids`. Labels
therefore stay valid when the corpus is re-chunked.

"@k" always means the top k *chunks* returned, which is what the LLM
sees, not the top k distinct articles.
"""

import json
import math
from pathlib import Path


DEFAULT_QUESTIONS = Path(__file__).with_name("vet_questions.jsonl")

# Score field each retrieval method writes into its results.
SCORE_FIELDS = {
    "bm25": "score",
    "dense": "score",
    "hybrid": "rrf_score",
    "rerank": "reranker_score",
}


def load_questions(path=DEFAULT_QUESTIONS):

    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def is_answerable(question):

    return question["expected_behavior"] == "answer" and bool(
        question["gold_pmcids"]
    )


def word_count(text):

    return len((text or "").split())


def first_relevant_rank(results, gold):
    """1-based rank of the first chunk from a gold article, or None."""

    for rank, result in enumerate(results, start=1):
        if result.get("pmcid") in gold:
            return rank

    return None


def unique_pmcids(results):

    seen = []

    for result in results:
        pmcid = result.get("pmcid")
        if pmcid not in seen:
            seen.append(pmcid)

    return seen


def ndcg(results, gold):
    """Binary nDCG over distinct articles in ranked order."""

    articles = unique_pmcids(results)

    dcg = sum(
        1.0 / math.log2(position + 2)
        for position, pmcid in enumerate(articles)
        if pmcid in gold
    )

    ideal = sum(
        1.0 / math.log2(position + 2)
        for position in range(min(len(gold), len(articles)))
    )

    return dcg / ideal if ideal else 0.0


def within_budget(results, budget_words):
    """Leading results whose combined length fits a context budget."""

    kept = []
    used = 0

    for result in results:
        words = word_count(result.get("chunk_text"))
        if kept and used + words > budget_words:
            break
        kept.append(result)
        used += words

    return kept


def question_metrics(results, question, ks=(1, 3, 5, 10), budget_words=2000):
    """Metrics for one answerable question's ranked chunk list."""

    gold = set(question["gold_pmcids"])

    rank = first_relevant_rank(results, gold)

    top_k = results[:max(ks)]

    row = {f"hit@{k}": float(rank is not None and rank <= k) for k in ks}

    row["mrr"] = 1.0 / rank if rank and rank <= max(ks) else 0.0

    row["recall"] = len(gold & set(unique_pmcids(top_k))) / len(gold)

    row["ndcg"] = ndcg(top_k, gold)

    row["hit@budget"] = float(
        first_relevant_rank(within_budget(results, budget_words), gold)
        is not None
    )

    row["context_words"] = sum(
        word_count(result.get("chunk_text")) for result in top_k
    )

    return row


def top_score(results, method):

    if not results:
        return float("-inf")

    return float(results[0].get(SCORE_FIELDS[method], float("-inf")))


def auroc(positive_scores, negative_scores):
    """
    Probability that a random answerable question scores above a random
    unanswerable one (ties count half). 0.5 means the top retrieval score
    says nothing about whether the corpus can answer the question.
    """

    if not positive_scores or not negative_scores:
        return float("nan")

    wins = 0.0

    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5

    return wins / (len(positive_scores) * len(negative_scores))
