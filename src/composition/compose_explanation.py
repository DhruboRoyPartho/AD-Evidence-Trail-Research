"""
src/composition/compose_explanation.py
─────────────────────────────────────────────────────────────────────────────
Milestone 5a — Constrained LLM composition (§8.5).

Calls `medgemma:4b` via Ollama to produce a claim-grounded explanation.
Every sentence in the output must cite at least one `claim_id` from the
input list.  The tagging contract is enforced **structurally** via a JSON
schema in the prompt — not by hoping the model will comply.

The research guarantee (§3): *"every fact the LLM is allowed to state is
materialized as a deterministic, source-cited object before the LLM runs."*
This module is the only place in the pipeline where the LLM is called.

Public API
──────────
ExplanationSentence                         — dataclass
Explanation                                 — dataclass
OllamaUnavailableError                      — exception
build_prompt(claims, patient_summary)       -> str
compose_explanation(claims, patient_id, …)  -> Explanation

Runnable as a script
────────────────────
    python -m src.composition.compose_explanation \\
        --patient patient:row_0000 \\
        [--graph PATH] [--model medgemma:4b]

Exit-code 0 on success, 1 on Ollama error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="[%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("compose_explanation")

# ── Constants ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "medgemma:4b"
DEFAULT_GRAPH = REPO_ROOT / "data" / "primekg" / "ad_subgraph_anchored.gpickle"

# ── Diagnostic scoring rubric (shared across ALL baseline conditions) ─────────
# The diagnosis/risk_score must reflect the patient's own clinical measurements,
# not a fixed placeholder. Early versions of every prompt template carried a
# literal example value ("risk_score": 0.85); the small model copied it verbatim
# for every patient, collapsing diagnostic AUROC to chance (0.50) whenever the
# label-correlated CDR field was withheld. This rubric is applied IDENTICALLY to
# LLM-only, Vanilla-RAG, and Full-Pipeline so the conditions differ only in their
# *evidence* channel, never in their diagnostic instruction. The guidance encodes
# only standard clinical knowledge about MMSE/nWBV — the same non-withheld fields
# every condition already sees — and never the label (Group) or its proxy (CDR).
_RISK_SCORING_GUIDANCE = """\
Diagnostic scoring guidance (base the score on THIS patient's numbers, never a fixed default):
- MMSE (Mini-Mental State Examination, 0–30): 24–30 ~ normal, 18–23 ~ mild impairment, below 18 ~ moderate-to-severe. LOWER MMSE ⇒ HIGHER Alzheimer's risk.
- nWBV (normalized whole-brain volume): LOWER values indicate more brain atrophy ⇒ HIGHER risk.
- Combine these into a calibrated risk_score in [0.0, 1.0]; set "diagnosis" to "positive" when risk is high, "negative" when low. The score MUST vary with the patient's MMSE/nWBV — do not output a constant."""

# Prompt template — the JSON schema is explicit so the model can't produce
# untagged prose even if it tries.
_PROMPT_TEMPLATE = """\
You are a clinical AI assistant helping explain an Alzheimer's disease \
patient's condition to a clinician.

STRICT RULES — follow them exactly:
1. Base EVERY sentence ONLY on the evidence claims listed below.
2. Do NOT introduce any fact not present in those claims.
3. Each sentence must cite the claim ID(s) it uses.
4. Respond ONLY with a JSON object — no markdown, no commentary outside JSON.

Patient summary: {patient_summary}

Evidence claims (cite ONLY IDs from this list):
{claims_block}

{risk_scoring_guidance}

Respond with this exact JSON schema:
{{
  "sentences": [
    {{"text": "<one factual sentence>", "claim_ids": ["C0001"]}},
    {{"text": "<another sentence>",    "claim_ids": ["C0002", "C0003"]}}
  ],
  "diagnosis": "<positive or negative>",
  "risk_score": <computed float 0.0-1.0>
}}

Rules for the JSON:
- "sentences": array of objects.
- "text": one sentence only, no trailing newline.
- "claim_ids": non-empty list of IDs from the claims above.
- "diagnosis": strictly "positive" (high risk of AD) or "negative" (low risk).
- "risk_score": float between 0.0 and 1.0, computed per the scoring guidance above.
- Produce 2–4 sentences total.
- Do not add any keys other than the three requested above.\
"""


# ── Exceptions ────────────────────────────────────────────────────────────────

class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama is not reachable or the model is not loaded."""


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ExplanationSentence:
    """One sentence of the composed explanation, with its cited claim IDs."""
    text: str
    claim_ids: list[str] = field(default_factory=list)


@dataclass
class Explanation:
    """
    The full composed explanation for one patient.

    Attributes
    ----------
    patient_id  : the patient's node key
    sentences   : list of ExplanationSentence objects (may be empty on error)
    predicted_diagnosis: "positive" or "negative"
    predicted_risk_score: float between 0.0 and 1.0
    raw_json    : the model's raw string response (preserved for audit)
    prompt_used : the full prompt sent to the model (preserved for audit)
    model       : model identifier string, e.g. "medgemma:4b"
    """
    patient_id: str
    sentences: list[ExplanationSentence]
    predicted_diagnosis: str
    predicted_risk_score: float
    raw_json: str
    prompt_used: str
    model: str

    @property
    def full_text(self) -> str:
        """Convenience: join sentence texts with spaces."""
        return " ".join(s.text for s in self.sentences)

    @property
    def all_cited_ids(self) -> list[str]:
        """All claim_ids referenced across all sentences, deduplicated."""
        seen: list[str] = []
        for s in self.sentences:
            for cid in s.claim_ids:
                if cid not in seen:
                    seen.append(cid)
        return seen


# ── Prompt building ───────────────────────────────────────────────────────────

def build_prompt(
    claims,           # list[Claim] — avoid circular import with type hint
    patient_summary: str,
) -> str:
    """
    Construct the full prompt to send to medgemma:4b.

    The claims block renders each claim as "[claim_id] gloss" so the model
    knows exactly which IDs are valid to cite.

    Parameters
    ----------
    claims          : list of Claim objects
    patient_summary : one-line patient description (from build_query or manual)

    Returns
    -------
    str — the complete prompt string
    """
    if not claims:
        claims_block = "(no claims available)"
    else:
        lines = [f"[{c.claim_id}] {c.gloss}" for c in claims]
        claims_block = "\n".join(lines)

    return _PROMPT_TEMPLATE.format(
        patient_summary=patient_summary,
        claims_block=claims_block,
        risk_scoring_guidance=_RISK_SCORING_GUIDANCE,
    )


# ── Ollama interface ──────────────────────────────────────────────────────────

def _call_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """
    Send one chat turn to Ollama and return the model's text response.

    Uses temperature=0 for maximum schema conformance.

    Raises
    ------
    OllamaUnavailableError  if Ollama is not running or the model not found.
    """
    try:
        import ollama  # noqa: PLC0415 — lazy import keeps tests fast
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        # ollama ≥0.2 returns an object; .message.content is the text
        content = response.message.content
        return str(content)
    except Exception as exc:
        # Wrap all Ollama / connection errors in a single, catchable type
        raise OllamaUnavailableError(
            f"Ollama call failed ({type(exc).__name__}): {exc}\n"
            "Ensure Ollama is running and 'medgemma:4b' is pulled."
        ) from exc


# ── JSON response parsing ─────────────────────────────────────────────────────

def _parse_response(raw: str) -> tuple[list[ExplanationSentence], str, float]:
    """
    Parse the model's JSON response into sentences, diagnosis, and risk score.

    Tolerates minor JSON noise (leading/trailing whitespace, markdown fences).
    Returns an empty list and default values on any parse failure.

    Parameters
    ----------
    raw : the raw string returned by the model

    Returns
    -------
    (sentences, diagnosis, risk_score) — defaults to ([], "unknown", 0.0) on failure
    """
    # Strip markdown code fences if present (model sometimes adds them)
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # Drop first and last fence lines
        inner = [l for l in lines if not l.startswith("```")]
        text = "\n".join(inner).strip()

    try:
        data: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError as exc:
        log.warning("JSON parse failed: %s\nRaw response:\n%s", exc, raw[:500])
        return [], "unknown", 0.0

    sentences_raw = data.get("sentences", [])
    if not isinstance(sentences_raw, list):
        log.warning("'sentences' key is not a list in model response.")
        sentences_raw = []
        
    diagnosis = str(data.get("diagnosis", "unknown")).lower().strip()
    try:
        risk_score = float(data.get("risk_score", 0.0))
    except (ValueError, TypeError):
        risk_score = 0.0

    result: list[ExplanationSentence] = []
    for item in sentences_raw:
        if not isinstance(item, dict):
            continue
        text_val = str(item.get("text", "")).strip()
        ids_val = item.get("claim_ids", [])
        if not isinstance(ids_val, list):
            ids_val = [str(ids_val)] if ids_val else []
        ids_val = [str(i).strip() for i in ids_val if str(i).strip()]
        if text_val:
            result.append(ExplanationSentence(text=text_val, claim_ids=ids_val))

    return result, diagnosis, risk_score



# ── Public composition function ───────────────────────────────────────────────

def compose_explanation(
    claims,                          # list[Claim]
    patient_id: str,
    patient_summary: str = "",
    model: str = DEFAULT_MODEL,
    max_retries: int = 1,
) -> Explanation:
    """
    Call medgemma:4b to produce a claim-grounded, sentence-tagged explanation.

    Retry policy:
    - On malformed JSON, retry up to `max_retries` times with a correction
      message prepended to the original prompt.
    - After all retries exhausted → return Explanation with empty sentences.

    Parameters
    ----------
    claims          : list[Claim] — the evidence to ground the explanation on
    patient_id      : patient's node key (used in the returned dataclass)
    patient_summary : one-line patient description for the prompt header
    model           : Ollama model name (default "medgemma:4b")
    max_retries     : number of retries on malformed JSON (default 1)

    Returns
    -------
    Explanation — sentences may be empty if all retries failed.

    Raises
    ------
    OllamaUnavailableError  if Ollama is unreachable.
    """
    prompt = build_prompt(claims, patient_summary or f"Patient {patient_id}")
    raw_json = ""
    sentences: list[ExplanationSentence] = []
    diag = "unknown"
    risk = 0.0

    for attempt in range(max_retries + 1):
        if attempt == 0:
            current_prompt = prompt
        else:
            # Correction message for retry
            current_prompt = (
                "Your previous response was not valid JSON matching the required "
                "schema. Please try again.\n\n" + prompt
            )
            log.info("Retrying composition (attempt %d)…", attempt + 1)

        raw_json = _call_ollama(current_prompt, model=model)
        sentences, diag, risk = _parse_response(raw_json)

        if sentences:
            # Filter out any sentence whose claim_ids are entirely absent
            # from the input set — keep the sentence but log the bad IDs.
            valid_ids = {c.claim_id for c in claims}
            clean: list[ExplanationSentence] = []
            for s in sentences:
                good = [cid for cid in s.claim_ids if cid in valid_ids]
                bad  = [cid for cid in s.claim_ids if cid not in valid_ids]
                if bad:
                    log.warning(
                        "Sentence cites unknown claim IDs %s — stripped: %r",
                        bad, s.text,
                    )
                if good:       # keep sentence only if at least one valid ID remains
                    clean.append(ExplanationSentence(text=s.text, claim_ids=good))
                else:
                    log.warning("Dropping uncited sentence: %r", s.text)
            sentences = clean
            if sentences:
                break   # success
        else:
            log.warning(
                "Attempt %d/%d: empty sentences from model.",
                attempt + 1, max_retries + 1,
            )

    if not sentences:
        log.error(
            "All %d composition attempt(s) produced empty sentences. "
            "Check model availability and prompt.",
            max_retries + 1,
        )
    else:
        log.info(
            "Composed explanation for '%s': %d sentences, %d cited IDs.",
            patient_id, len(sentences),
            len({cid for s in sentences for cid in s.claim_ids}),
        )

    return Explanation(
        patient_id=patient_id,
        sentences=sentences,
        predicted_diagnosis=diag,
        predicted_risk_score=risk,
        raw_json=raw_json,
        prompt_used=prompt,
        model=model,
    )


# ── CLI entry-point ───────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compose a claim-grounded explanation for a patient.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--patient", required=True,
                   help="Patient node ID, e.g. 'patient:row_0000'")
    p.add_argument("--graph", default=str(DEFAULT_GRAPH))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--hop", type=int, default=4)
    p.add_argument("--top-n", type=int, default=10)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from src.graph.load_primekg import load_saved_graph          # noqa: PLC0415
    from src.retrieval.path_retrieval import retrieve_paths       # noqa: PLC0415
    from src.claims.build_claims import paths_to_claims           # noqa: PLC0415
    from src.retrieval.path_retrieval import build_query          # noqa: PLC0415

    try:
        G = load_saved_graph(args.graph)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    try:
        ranked = retrieve_paths(G, args.patient, hop=args.hop, top_n=args.top_n)
    except KeyError as exc:
        log.error("%s", exc)
        return 1

    claims = paths_to_claims(G, ranked)
    summary = build_query(G, args.patient)

    try:
        explanation = compose_explanation(claims, args.patient, summary,
                                          model=args.model)
    except OllamaUnavailableError as exc:
        log.error("%s", exc)
        return 1

    print(f"\n{'='*70}")
    print(f"Explanation for {args.patient}")
    print(f"{'='*70}")
    for i, s in enumerate(explanation.sentences, 1):
        print(f"\n[{i}] {s.text}")
        print(f"     Cited: {s.claim_ids}")

    if not explanation.sentences:
        print("\n(No sentences produced — check model output above)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
