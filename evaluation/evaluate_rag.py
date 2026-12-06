"""
Evaluate the production RAG system (data/veterinary_pmc.db + the FAISS
index the app uses) on the veterinary question set.

Retrieval only (fast):

    python -m evaluation.evaluate_rag --methods bm25,dense,hybrid,rerank

Retrieval + LLM generation through Ollama (slow: one LLM call per
question per method):

    python -m evaluation.evaluate_rag --methods rerank --generate

Generation is scored on:
    abstention_correct  answerable questions should get differentials;
                        out-of-corpus and off-topic ones should abstain
                        (the ambiguous question is not scored)
    cites_gold          a supporting citation points at a gold article
    diagnosis_match     an expected diagnosis term appears in the
                        differentials' diagnosis names or reasoning

Writes evaluation/results/rag_eval_<timestamp>.csv (one row per question
and method), plus _generations.jsonl with raw LLM output when --generate
is set.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from evaluation.metrics import (
    DEFAULT_QUESTIONS,
    auroc,
    is_answerable,
    load_questions,
    question_metrics,
    top_score,
)
from retrieval.retrieval_algorithms import SEARCH_METHODS, get_default_retriever


def cited_pmcids(generation, evidence):
    """PMCIDs the LLM cited, resolving evidence indexes and chunk IDs."""

    by_chunk = {item["chunk_id"]: item["pmcid"] for item in evidence}

    cited = set()

    for differential in generation.get("differentials") or []:

        for support in differential.get("supporting_evidence") or []:

            if not isinstance(support, dict):
                continue

            pmcid = support.get("pmcid")
            if isinstance(pmcid, str) and pmcid.startswith("PMC"):
                cited.add(pmcid)

            chunk_id = support.get("chunk_id")
            if chunk_id in by_chunk:
                cited.add(by_chunk[chunk_id])

            document_id = support.get("document_id")
            if isinstance(document_id, int) and 0 <= document_id < len(evidence):
                cited.add(evidence[document_id]["pmcid"])

    return cited


def diagnosis_match(generation, expected):

    text = " ".join(
        f"{d.get('diagnosis', '')} {d.get('reasoning', '')}"
        for d in generation.get("differentials") or []
        if isinstance(d, dict)
    ).lower()

    return any(term.lower() in text for term in expected)


def score_generation(generation, evidence, question):

    abstained = bool(generation.get("abstain")) or not generation.get(
        "differentials"
    )

    row = {"abstained": abstained}

    expected = question["expected_behavior"]

    if expected in ("answer", "abstain"):
        row["abstention_correct"] = abstained == (expected == "abstain")

    if is_answerable(question):
        row["cites_gold"] = bool(
            cited_pmcids(generation, evidence) & set(question["gold_pmcids"])
        )
        row["diagnosis_match"] = diagnosis_match(
            generation, question["expected_diagnoses"]
        )

    return row


def main():

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--methods", default="bm25,dense,hybrid,rerank")
    parser.add_argument("--top-k", type=int, default=10,
                        help="chunks retrieved and passed to the LLM")
    parser.add_argument("--generate", action="store_true",
                        help="also run the LLM (needs Ollama running)")
    parser.add_argument("--model", default=None,
                        help="Ollama model (default: the generation "
                             "module's MODEL_NAME)")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--ids", default=None,
                        help="comma-separated question IDs to run")
    parser.add_argument("--out", default="evaluation/results")
    args = parser.parse_args()

    methods = args.methods.split(",")

    unknown = set(methods) - set(SEARCH_METHODS)
    if unknown:
        parser.error(f"unknown methods: {sorted(unknown)}")

    questions = load_questions(args.questions)

    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]

    if args.generate:
        from generation.rag_llm_prompt import MODEL_NAME, generate_differentials
        model = args.model or MODEL_NAME

    retriever = get_default_retriever()

    rows = []
    generations = []

    for method in methods:

        for question in questions:

            started = time.perf_counter()
            results = retriever.search(
                question["question"], method=method, top_k=args.top_k
            )
            retrieval_ms = (time.perf_counter() - started) * 1000

            row = {
                "method": method,
                "question_id": question["id"],
                "category": question["category"],
                "answerable": is_answerable(question),
                "top_score": top_score(results, method),
                "retrieval_ms": retrieval_ms,
                "retrieved_pmcids": " ".join(
                    dict.fromkeys(r["pmcid"] for r in results)
                ),
            }

            if row["answerable"]:
                row.update(question_metrics(
                    results,
                    question,
                    ks=tuple(k for k in (1, 3, 5, 10) if k <= args.top_k),
                ))

            if args.generate:
                started = time.perf_counter()
                generation = generate_differentials(
                    question["question"], results, model=model
                )
                row["generation_s"] = time.perf_counter() - started
                row.update(score_generation(generation, results, question))
                generations.append({
                    "method": method,
                    "question_id": question["id"],
                    "generation": generation,
                })

            rows.append(row)

            print(f"{method:<7} {question['id']} "
                  f"hit@5={row.get('hit@5', '-')} "
                  f"abstained={row.get('abstained', '-')}")

    frame = pd.DataFrame(rows)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    csv_path = out_dir / f"rag_eval_{stamp}.csv"
    frame.to_csv(csv_path, index=False)

    if generations:
        with open(out_dir / f"rag_eval_{stamp}_generations.jsonl", "w") as f:
            for item in generations:
                f.write(json.dumps(item) + "\n")

    # Summary per method.
    summaries = []

    for method, group in frame.groupby("method", sort=False):

        answerable = group[group["answerable"]]
        unanswerable = group[
            (~group["answerable"]) & (group["category"] != "ambiguous")
        ]

        summary = {"method": method}

        for column in ("hit@1", "hit@5", "hit@10", "mrr", "recall", "ndcg",
                       "cites_gold", "diagnosis_match"):
            if column in answerable:
                summary[column] = answerable[column].astype(float).mean()

        if "abstention_correct" in group:
            summary["abstention_acc"] = (
                group["abstention_correct"].dropna().astype(float).mean()
            )

        summary["abstain_auroc"] = auroc(
            answerable["top_score"].tolist(),
            unanswerable["top_score"].tolist()
        )

        summary["retrieval_ms"] = group["retrieval_ms"].median()

        if "generation_s" in group:
            summary["generation_s"] = group["generation_s"].median()

        summaries.append(summary)

    print("\n" + pd.DataFrame(summaries).round(3).to_string(index=False))
    print(f"\nSaved {csv_path}")


if __name__ == "__main__":
    main()
