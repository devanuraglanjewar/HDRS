import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional

from src.core.prompts import sentence_mitigation_prompt
from src.core.settings import (
    MITIGATION_ABSTAIN_TEXT,
    MITIGATION_EVIDENCE_THRESHOLD,
    MITIGATION_RISK_THRESHOLD,
    MITIGATION_TOP_K,
)
from src.services.detector.signals.grounding import compute_sentence_grounding

logger = logging.getLogger(__name__)


def _sanitize_rewritten_sentence(text: str) -> str:
    """Clean LLM rewrite output, stripping quotes, chunk labels, and extra whitespace."""
    if not text:
        return ""
    cleaned = text.strip().strip('"').strip("'").strip()
    cleaned = re.sub(r"(?i)\bchunk\s*\d+\b", "", cleaned)
    cleaned = re.sub(r"(?i)\bHaluEval_Doc_\d+\b", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" +([,.!?])", r"\1", cleaned).strip()
    return cleaned


class MitigationService:
    """Phase 3 selective segment-level mitigation service.

    For sentences flagged above `risk_threshold` by Phase 2, performs:
      1. Targeted re-retrieval using the flagged sentence as the query.
      2. Evidence sufficiency check.
      3. Selective regeneration conditioned strictly on new evidence, OR
         safe abstention when evidence is insufficient.
      4. Clean reassembly preserving all unflagged sentences.
    """

    def __init__(
        self,
        risk_threshold: float = MITIGATION_RISK_THRESHOLD,
        evidence_threshold: float = MITIGATION_EVIDENCE_THRESHOLD,
        re_retrieve_top_k: int = MITIGATION_TOP_K,
        abstain_text: str = MITIGATION_ABSTAIN_TEXT,
    ):
        self.risk_threshold = float(risk_threshold)
        self.evidence_threshold = float(evidence_threshold)
        self.re_retrieve_top_k = int(re_retrieve_top_k)
        self.abstain_text = abstain_text

    def mitigate_answer(
        self,
        query: str,
        answer: str,
        detection_result: Dict[str, Any],
        retrieve_fn: Callable[..., List[Dict[str, Any]]],
        generate_fn: Callable[[str, str], str],
        source_filter: Optional[str] = None,
        risk_threshold: Optional[float] = None,
        evidence_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Selectively mitigate flagged sentences in an answer."""
        start_time = time.time()
        r_thresh = self.risk_threshold if risk_threshold is None else float(risk_threshold)
        e_thresh = self.evidence_threshold if evidence_threshold is None else float(evidence_threshold)

        sentences = (detection_result or {}).get("sentences") or []
        if not answer or not answer.strip() or not sentences:
            return {
                "enabled": True,
                "original_answer": answer or "",
                "mitigated_answer": answer or "",
                "mitigation_applied": False,
                "stats": {
                    "total_sentences": len(sentences),
                    "kept_count": len(sentences),
                    "rewritten_count": 0,
                    "abstained_count": 0,
                    "mitigation_latency_ms": 0.0,
                },
                "sentences": [],
            }

        sentence_records: List[Dict[str, Any]] = []
        final_parts: List[str] = []
        kept_count = 0
        rewritten_count = 0
        abstained_count = 0

        for idx, sent_info in enumerate(sentences):
            sent_text = (sent_info.get("text") or "").strip()
            risk_score = float(sent_info.get("risk_score", 0.0))

            if not sent_text:
                continue

            # Node 1: Risk Gate — keep safe sentences untouched
            if risk_score < r_thresh:
                kept_count += 1
                final_parts.append(sent_text)
                sentence_records.append({
                    "index": sent_info.get("index", idx),
                    "original_text": sent_text,
                    "final_text": sent_text,
                    "action": "kept",
                    "risk_before": round(risk_score, 4),
                    "evidence_score": None,
                    "evidence_chunks": [],
                })
                continue

            # Node 2: Targeted Re-Retrieval using the flagged sentence as query
            new_chunks: List[Dict[str, Any]] = []
            try:
                new_chunks = retrieve_fn(
                    sent_text,
                    top_k=self.re_retrieve_top_k,
                    source_filter=source_filter,
                ) or []
            except Exception as err:
                logger.warning("Targeted re-retrieval failed for sentence %d: %s", idx, err)

            # Node 3: Evidence Sufficiency Gate
            grounding_score = compute_sentence_grounding(sent_text, new_chunks) if new_chunks else 0.0
            max_chunk_score = max((float(c.get("score", 0.0)) for c in new_chunks), default=0.0)
            evidence_score = max(grounding_score, max_chunk_score)

            final_text = self.abstain_text
            action = "abstained"

            if new_chunks and evidence_score >= e_thresh:
                evidence_text = "\n\n".join(
                    (c.get("text", "") if isinstance(c, dict) else str(c)).strip()
                    for c in new_chunks
                    if (c.get("text", "") if isinstance(c, dict) else str(c)).strip()
                )
                if evidence_text:
                    prompt = sentence_mitigation_prompt(
                        sentence=sent_text,
                        evidence=evidence_text,
                        original_query=query,
                    )
                    system_inst = (
                        "You are a strict fact-checking editor. Rewrite claims using ONLY the provided evidence "
                        "or output ABSTAIN."
                    )
                    try:
                        raw_rewrite = generate_fn(prompt, system_inst)
                        cleaned_rewrite = _sanitize_rewritten_sentence(raw_rewrite)
                        if (
                            cleaned_rewrite
                            and cleaned_rewrite.upper() != "ABSTAIN"
                            and not cleaned_rewrite.upper().startswith("ABSTAIN")
                            and not cleaned_rewrite.startswith("Error generating answer:")
                        ):
                            post_grounding = compute_sentence_grounding(cleaned_rewrite, new_chunks)
                            if post_grounding >= e_thresh:
                                final_text = cleaned_rewrite
                                action = "rewritten"
                    except Exception as err:
                        logger.warning("Selective regeneration failed for sentence %d: %s", idx, err)

            if action == "rewritten":
                rewritten_count += 1
            else:
                abstained_count += 1

            final_parts.append(final_text)
            sentence_records.append({
                "index": sent_info.get("index", idx),
                "original_text": sent_text,
                "final_text": final_text,
                "action": action,
                "risk_before": round(risk_score, 4),
                "evidence_score": round(float(evidence_score), 4),
                "evidence_chunks": [
                    {
                        "text": (c.get("text", "") if isinstance(c, dict) else str(c))[:300],
                        "source": (c.get("metadata") or {}).get("source", "Unknown") if isinstance(c, dict) else "Unknown",
                        "score": round(float(c.get("score", 0.0)), 4) if isinstance(c, dict) else 0.0,
                    }
                    for c in new_chunks[:self.re_retrieve_top_k]
                ],
            })

        # Node 5: Reassemble & deduplicate abstentions
        mitigated_answer = self._reassemble_answer(final_parts)
        elapsed_ms = round((time.time() - start_time) * 1000.0, 2)
        mitigation_applied = (rewritten_count > 0) or (abstained_count > 0)

        return {
            "enabled": True,
            "original_answer": answer,
            "mitigated_answer": mitigated_answer,
            "mitigation_applied": mitigation_applied,
            "stats": {
                "total_sentences": len(sentence_records),
                "kept_count": kept_count,
                "rewritten_count": rewritten_count,
                "abstained_count": abstained_count,
                "mitigation_latency_ms": elapsed_ms,
            },
            "sentences": sentence_records,
        }

    def _reassemble_answer(self, parts: List[str]) -> str:
        """Join sentences while collapsing duplicate consecutive or all-abstained notices."""
        if not parts:
            return ""
        deduped: List[str] = []
        for part in parts:
            if part == self.abstain_text and deduped and deduped[-1] == self.abstain_text:
                continue
            deduped.append(part)
        if all(p == self.abstain_text for p in deduped):
            return self.abstain_text
        return " ".join(deduped).strip()
