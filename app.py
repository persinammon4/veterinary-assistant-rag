"""
Streamlit frontend for the Veterinary Differential Diagnosis RAG Assistant.

    streamlit run app.py

Needs the database and FAISS index under data/ and, for differentials,
a running Ollama server with the generation model pulled
(`ollama pull qwen2.5:7b`).
"""

import glob
import os
import time

import pandas as pd
import streamlit as st

from evaluation.metrics import load_questions
from generation.rag_llm_prompt import (
    MODEL_NAME,
    generate_differentials,
    warm_up_model,
)
from retrieval.generate_embeddings import load_encoder
from retrieval.retrieval_algorithms import (
    QUERY_MODEL,
    get_default_retriever,
    get_reranker,
    parse_tags,
)


# Corpus + index to serve. Override with environment variables (see
# docker-compose.yml) so the deployed app can point at a rebuilt index
# without code changes. The DB and index MUST come from the same build.
DB_PATH = os.getenv("VET_RAG_DB", "data/veterinary_pmc.db")
INDEX_PATH = os.getenv("VET_RAG_INDEX", "data/indexes/veterinary_hnsw.index")
CHUNK_IDS_PATH = os.getenv("VET_RAG_CHUNK_IDS", "data/indexes/chunk_ids.npy")


METHOD_LABELS = {
    "rerank": "Hybrid + cross-encoder rerank (best, slowest)",
    "hybrid": "Hybrid (BM25 + dense, RRF)",
    "dense": "Dense (MedCPT)",
    "bm25": "BM25 keyword",
}

SCORE_LABELS = {
    "rerank": ("reranker_score", "Reranker score"),
    "hybrid": ("rrf_score", "RRF score"),
    "dense": ("score", "Cosine similarity"),
    "bm25": ("score", "BM25 score"),
}


st.set_page_config(
    page_title="Veterinary Differential Assistant",
    page_icon="🩺",
    layout="wide",
)


# ------------------------------------------------------------
# Cached resources
# ------------------------------------------------------------

@st.cache_resource(show_spinner="Loading corpus, index and models…")
def load_system():
    """Load everything once per server process so queries stay fast."""

    retriever = get_default_retriever(DB_PATH, INDEX_PATH, CHUNK_IDS_PATH)
    load_encoder(QUERY_MODEL)
    get_reranker()

    # Load the LLM into GPU memory now so the first question does not pay
    # the model-load cost. Failure is non-fatal: retrieval still works.
    warm_up_model()

    species = sorted({
        tag
        for chunk in retriever.chunk_metadata.values()
        for tag in parse_tags(chunk.get("species"))
    })

    return retriever, species


@st.cache_data
def example_questions():

    try:
        questions = load_questions()
    except FileNotFoundError:
        return []

    return [q["question"] for q in questions if q["category"] != "off_topic"]


# ------------------------------------------------------------
# Rendering helpers
# ------------------------------------------------------------

def article_link(item):

    title = item.get("title") or item.get("pmcid") or "Unknown article"
    pmcid = item.get("pmcid")
    url = item.get("source_url") or (
        f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None
    )

    return f"[{title}]({url})" if url else title


def resolve_citation(support, evidence):
    """Map an LLM citation back to the retrieved passage it refers to."""

    document_id = support.get("document_id")

    if isinstance(document_id, int) and 0 <= document_id < len(evidence):
        return document_id, evidence[document_id]

    for index, item in enumerate(evidence):
        if item.get("chunk_id") == support.get("chunk_id"):
            return index, item

    return None, None


def render_differentials(result, evidence):

    if result.get("abstain") or not result.get("differentials"):
        st.warning(
            "**The assistant abstained.** "
            + (result.get("abstention_reason")
               or "The retrieved literature did not support a differential.")
        )
        if result.get("raw_output"):
            with st.expander("Raw model output"):
                st.code(result["raw_output"])
        return

    for differential in result["differentials"]:

        rank = differential.get("rank", "")
        diagnosis = differential.get("diagnosis", "Unnamed diagnosis")

        with st.expander(f"**{rank}. {diagnosis}**", expanded=rank == 1):

            st.markdown(differential.get("reasoning", ""))

            supports = differential.get("supporting_evidence") or []

            if supports:
                st.markdown("**Supporting evidence**")

            for support in supports:

                if not isinstance(support, dict):
                    continue

                index, item = resolve_citation(support, evidence)

                source = (
                    f"Evidence {index}: {article_link(item)}"
                    if item else "Unresolved citation"
                )

                st.markdown(f"- {support.get('claim', '')}  \n  _{source}_")

            if differential.get("limitations"):
                st.caption(f"Limitations: {differential['limitations']}")

    if result.get("overall_limitations"):
        st.info(f"**Overall limitations:** {result['overall_limitations']}")


def render_evidence(evidence, method):

    score_field, score_label = SCORE_LABELS[method]

    for index, item in enumerate(evidence):

        species = ", ".join(parse_tags(item.get("species"))) or "untagged"

        header = (
            f"Evidence {index} · {item.get('pmcid')} · "
            f"{score_label} {item.get(score_field, float('nan')):.3f}"
        )

        with st.expander(header):
            st.markdown(f"**{article_link(item)}**")
            st.caption(
                f"{item.get('journal') or ''} · "
                f"{item.get('publication_date') or ''} · "
                f"Section: {item.get('section') or '—'} · "
                f"Species tags: {species}"
            )
            st.write(item.get("chunk_text", ""))


# ------------------------------------------------------------
# Pages
# ------------------------------------------------------------

def ask_page():

    retriever, species_options = load_system()

    with st.sidebar:

        st.header("Settings")

        method = st.selectbox(
            "Retrieval method",
            list(METHOD_LABELS),
            format_func=METHOD_LABELS.get,
        )

        top_k = st.slider("Passages to retrieve", 3, 15, 8)

        species = st.selectbox(
            "Only use literature tagged with species",
            ["Any"] + species_options,
        )

        generate = st.toggle(
            "Generate differentials with the LLM", value=True,
            help="Turn off to inspect retrieval only (no Ollama needed).",
        )

        model = st.text_input("Ollama model", value=MODEL_NAME,
                              disabled=not generate)

    examples = example_questions()

    def use_example():
        if st.session_state.example:
            st.session_state.case = st.session_state.example

    st.selectbox(
        "Try a question from the test set",
        [""] + examples,
        key="example",
        on_change=use_example,
    )

    with st.form("case_form"):
        query = st.text_area(
            "Describe the case",
            key="case",
            height=140,
            placeholder="Species, breed, age, history, clinical signs, "
                        "lab or imaging findings…",
        )
        submitted = st.form_submit_button("Analyze", type="primary")

    if submitted:

        if not query.strip():
            st.error("Enter a case description first.")
            return

        run = {"query": query, "method": method}

        with st.status("Searching the literature…", expanded=False) as status:

            started = time.perf_counter()
            evidence = retriever.search(
                query,
                method=method,
                top_k=top_k,
                species=None if species == "Any" else species,
            )
            run["retrieval_s"] = time.perf_counter() - started
            run["evidence"] = evidence

            if generate and evidence:
                status.update(label=f"Generating differentials with {model}…")
                started = time.perf_counter()
                try:
                    run["result"] = generate_differentials(
                        query, evidence, model=model
                    )
                except Exception as error:  # Ollama down, model missing, …
                    run["error"] = str(error)
                run["generation_s"] = time.perf_counter() - started

            status.update(label="Done", state="complete")

        st.session_state.last_run = run

    run = st.session_state.get("last_run")

    if not run:
        st.info(
            "Describe a case and press **Analyze**. The assistant retrieves "
            "veterinary literature from PubMed Central and organizes "
            "possible differentials. It is a research aid, not a substitute "
            "for examination by a veterinarian."
        )
        return

    timing = f"Retrieval {run['retrieval_s']:.1f} s"
    if "generation_s" in run:
        timing += f" · generation {run['generation_s']:.1f} s"
    st.caption(timing)

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Differentials")
        if not run["evidence"]:
            st.warning("No passages matched. Try a broader description or "
                       "remove the species filter.")
        elif "error" in run:
            st.error(
                f"Generation failed: {run['error']}\n\n"
                "Is Ollama running (`ollama serve`) and is the model "
                "pulled (`ollama pull qwen2.5:7b`)?"
            )
        elif "result" in run:
            render_differentials(run["result"], run["evidence"])
        else:
            st.caption("Generation is turned off.")

    with right:
        st.subheader(f"Retrieved literature ({len(run['evidence'])})")
        render_evidence(run["evidence"], run["method"])


def latest(pattern):

    files = [
        path for path in glob.glob(pattern)
        if not path.endswith("_questions.csv")
    ]

    return max(files, key=os.path.getmtime) if files else None


def experiments_page():

    st.header("Experiment results")

    path = latest("evaluation/results/chunk_experiment_*.csv")

    if not path:
        st.info("No chunking results yet. Run "
                "`python -m evaluation.chunk_experiment`.")
    else:
        st.subheader("Chunk size × overlap × retrieval method")
        st.caption(path)

        frame = pd.read_csv(path)
        frame["config"] = (
            frame["chunk_size"].astype(str) + "w/"
            + frame["overlap"].astype(str) + "o"
            + frame["embed_max_tokens"].map(
                lambda t: "" if pd.isna(t) else f"/{int(t)}tok"
            )
        )

        metric = st.selectbox(
            "Metric",
            [c for c in ("hit@5", "mrr", "hit@1", "hit@10", "recall",
                         "ndcg", "hit@budget", "abstain_auroc",
                         "latency_ms") if c in frame.columns],
        )

        st.bar_chart(
            frame.pivot_table(index="config", columns="method",
                              values=metric),
            stack=False,
        )

        st.dataframe(frame.drop(columns="config"), hide_index=True)

    path = latest("evaluation/results/rag_eval_*.csv")

    if path:
        st.subheader("End-to-end evaluation")
        st.caption(path)
        frame = pd.read_csv(path)
        numeric = [
            c for c in ("hit@1", "hit@5", "mrr", "abstention_correct",
                        "cites_gold", "diagnosis_match", "retrieval_ms",
                        "generation_s") if c in frame.columns
        ]
        frame[numeric] = frame[numeric].astype(float)
        st.dataframe(frame.groupby("method")[numeric].mean().round(3))


st.title("🩺 Veterinary Differential Assistant")

ask_tab, experiments_tab = st.tabs(["Ask", "Experiments"])

with ask_tab:
    ask_page()

with experiments_tab:
    experiments_page()
