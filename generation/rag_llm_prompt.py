import ollama
import json
import os


# Generation model and context size. Override with environment variables
# (docker-compose.yml sets them) -- e.g. OLLAMA_MODEL=qwen2.5:14b on a 24 GB
# GPU such as the L4.
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))

# How long Ollama keeps the model in GPU memory after a request. "-1" keeps
# it loaded forever, which avoids a multi-second reload on the next query.
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "-1")

# Inside Docker Compose the Ollama service is reachable as "ollama";
# elsewhere assume a local `ollama serve`.
if os.path.exists("/.dockerenv"):
    OLLAMA_HOST = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
else:
    OLLAMA_HOST = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

client = ollama.Client(host=OLLAMA_HOST)


def _keep_alive():
    # Ollama accepts durations ("30m") or numbers of seconds (-1 = forever).
    try:
        return int(KEEP_ALIVE)
    except ValueError:
        return KEEP_ALIVE


def warm_up_model(model=MODEL_NAME):
    """
    Load the model into (GPU) memory ahead of the first real query, with
    the same context size so Ollama does not reload it later. Returns True
    on success; never raises.
    """

    try:
        client.generate(
            model=model,
            prompt="",
            options={"num_ctx": NUM_CTX},
            keep_alive=_keep_alive(),
        )
        return True
    except Exception as error:  # Ollama down or model not pulled yet
        print(f"LLM warm-up skipped ({model} @ {OLLAMA_HOST}): {error}")
        return False


def generate_differentials(
    clinical_query,
    evidence,
    model=MODEL_NAME
):
    """
    Generate evidence-grounded veterinary
    differential diagnoses.

    evidence: list of retrieved passage dictionaries.
    """

    # Build evidence context
    evidence_context = []

    for i, item in enumerate(evidence):

        evidence_context.append(
            f"""
            Evidence ID: {i}
            Chunk ID: {item.get('chunk_id', 'Unknown')}
            PMCID: {item.get('pmcid', 'Unknown')}
            Article: {item.get('title', 'Unknown')}
            Section: {item.get('section', 'Unknown')}

            Passage:
            {item.get('chunk_text', '')}
            """
        )

    context = "\n\n".join(evidence_context)

    system_prompt = """
    You are a veterinary literature research assistant.

    Your task is to organize potential differential
    diagnoses using the clinical information and
    retrieved scientific literature.

    Rules:

    1. Use the supplied evidence as the basis for
       literature-supported claims.

    2. Do not invent scientific references or citations.

    3. Distinguish direct evidence from clinical inference.

    4. Do not interpret retrieval scores as disease
       probabilities.

    5. Do not claim that a diagnosis is confirmed.

    6. If evidence is insufficient, state that clearly.

    7. Consider species-specific applicability.

    8. Return valid JSON only.
    """

    user_prompt = f"""
    CLINICAL CASE:

    {clinical_query}

    RETRIEVED VETERINARY LITERATURE:

    {context}

    TASK:

    Generate up to five potential differential diagnoses.

    Return JSON in this format:

    {{
        "abstain": false,
        "abstention_reason": null,
        "differentials": [
            {{
                "rank": 1,
                "diagnosis": "Diagnosis name",
                "reasoning": "Explanation of relevance",
                "supporting_evidence": [
                    {{
                        "document_id": 0,
                        "chunk_id": 0,
                        "pmcid": "PMC0000000",
                        "claim": "What the passage supports"
                    }}
                ],
                "limitations": "Limitations of the evidence"
            }}
        ],
        "overall_limitations": "Limitations of this analysis"
    }}

    If the evidence is insufficient, return:

    {{
        "abstain": true,
        "abstention_reason": "Explanation",
        "differentials": [],
        "overall_limitations": "Insufficient evidence"
    }}
    """

    response = client.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        format="json",
        options={
            "temperature": 0.1,
            "num_ctx": NUM_CTX
        },
        keep_alive=_keep_alive()
    )

    content = response["message"]["content"]

    try:
        result = json.loads(content)

    except json.JSONDecodeError:
        result = {
            "abstain": True,
            "abstention_reason": "The model returned invalid JSON.",
            "differentials": [],
            "overall_limitations": "Unparseable model output.",
            "raw_output": content
        }

    return result
