
import ollama
import json


MODEL_NAME = "qwen2.5:7b"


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

    # Build evidence context.
    evidence_context = []

    for i, item in enumerate(evidence):

        evidence_context.append(
            f"""
            Evidence ID: {i}
            PMCID: {item.get('pmcid', 'Unknown')}
            Article: {item.get('title', 'Unknown')}
            Section: {item.get('section', 'Unknown')}

            Passage:
            {item.get('chunk_text', '')}
            """
        )

    context = "\n\n".join(evidence_context)

    # Prompt the LLM.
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
                        "doi": doi_id,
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

    response = ollama.chat(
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
            "temperature": 0.1
        }
        keep_alive="30m"
    )

    result = json.loads(
        response["message"]["content"]
    )

    return result
