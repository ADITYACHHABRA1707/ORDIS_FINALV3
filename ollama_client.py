"""
ollama_client.py — Step 2: Ollama LLM integration.

Handles:
- HTTP calls to Ollama /api/chat endpoint
- Retry with exponential backoff
- Timeout management
- Confidence score extraction from response
- Safe JSON parsing of structured LLM output
"""

import json
import logging
import time
from typing import Optional

import httpx
import yaml

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

def _load_ollama_cfg(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["ollama"]


# ─────────────────────────────────────────────
# Core LLM caller
# ─────────────────────────────────────────────

class OllamaClient:
    """
    Thin wrapper around the Ollama /api/chat endpoint.

    Usage:
        client = OllamaClient()
        result = client.correct_chunk(raw_text, known_names)
    """

    def __init__(self, config_path: str = "config.yaml"):
        cfg = _load_ollama_cfg(config_path)
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.timeout = cfg["timeout_seconds"]
        self.max_retries = cfg["max_retries"]

    # ── public interface ──────────────────────

    def correct_chunk(
        self,
        raw_chunk: str,
        known_names: Optional[dict] = None,
        context_terms: Optional[dict] = None,
    ) -> dict:
        """
        Send a transcript chunk to the LLM for correction.

        Returns a dict with keys:
            cleaned_text      str
            detected_names    list[str]
            corrected_names   dict  {original: corrected}
            uncertain_flags   list[str]
            confidence_score  float  (0.0 – 1.0)

        On LLM failure → returns a safe fallback dict with the original text
        and a flag so the pipeline can route to human review.
        """
        system_prompt = self._build_system_prompt()
        user_message = self._build_user_message(
            raw_chunk,
            known_names or {},
            context_terms or {},
        )

        raw_response = self._call_with_retry(system_prompt, user_message)
        if raw_response is None:
            logger.warning("LLM call failed after all retries — routing to human review.")
            return self._fallback_response(raw_chunk)

        return self._parse_llm_response(raw_response, raw_chunk)

    # ── prompt builders ───────────────────────

    @staticmethod
    def _build_system_prompt() -> str:
        return (
            "You are a clinical transcription correction specialist working in a care home setting.\n\n"
            "Your ONLY job is to fix errors from voice-to-text (ASR) transcription.\n\n"
            "FIX THESE ERRORS:\n"
            "- Spelling mistakes (e.g. 'yestarday' → 'yesterday', 'givn' → 'given')\n"
            "- Grammar errors (e.g. 'he say' → 'he says')\n"
            "- Run-together words (e.g. 'sheis' → 'she is')\n"
            "- Medical homophones (e.g. 'all timers' → 'Alzheimer\\'s', 'patience' → 'patients')\n"
            "- Missing punctuation at obvious sentence boundaries\n"
            "- Name spellings using the KNOWN NAMES list provided\n\n"
            "NEVER DO THESE:\n"
            "- Do NOT rephrase or rewrite sentences\n"
            "- Do NOT change medication names or dosages unless clearly misspelled\n"
            "- Do NOT add clinical information not in the original\n"
            "- Do NOT shorten or abbreviate (keep 'Medications' not 'Meds')\n"
            "- Do NOT change numbers or frequencies\n\n"
            "CONFIDENCE SCORE GUIDE:\n"
            "- 0.9–1.0: All corrections are obvious and certain\n"
            "- 0.7–0.9: Most corrections certain, a few guesses\n"
            "- Below 0.7: Several uncertain corrections — flag them\n\n"
            "Return ONLY valid JSON, no extra text:\n"
            "{{\n"
            '  "cleaned_text": "<corrected text>",\n'
            '  "detected_names": ["<name1>"],\n'
            '  "corrected_names": {{"<original>": "<corrected>"}},\n'
            '  "uncertain_flags": ["<anything you were unsure about>"],\n'
            '  "confidence_score": <0.0 to 1.0>\n'
            "}}"
        )

    @staticmethod
    def _build_user_message(
        raw_chunk: str,
        known_names: dict,
        context_terms: dict = None,
    ) -> str:
        names_section = (
            json.dumps(known_names, ensure_ascii=False)
            if known_names else "{}"
        )
        # Context terms section: organisation-specific vocabulary (PRN, Floor 3, etc.)
        # Injected only when terms are present — keeps prompt concise otherwise.
        context_section = ""
        if context_terms:
            context_section = (
                f"KNOWN CONTEXT TERMS (organisation vocabulary — fix these mishearings):\n"
                f"{json.dumps(context_terms, ensure_ascii=False)}\n\n"
            )
        return (
            f"KNOWN NAMES (use these to fix name mishearings):\n{names_section}\n\n"
            f"{context_section}"
            f"RAW TRANSCRIPT TO CORRECT:\n{raw_chunk}\n\n"
            "Rules reminder:\n"
            "- Fix only ASR errors, preserve meaning exactly\n"
            "- If unsure about a correction, keep original and add to uncertain_flags\n"
            "- Never change drug names or dosages unless clearly a typo\n\n"
            "Return JSON with exactly these keys:\n"
            "cleaned_text, detected_names, corrected_names, uncertain_flags, confidence_score"
        )

    # ── HTTP + retry ──────────────────────────

    def _call_with_retry(
        self,
        system_prompt: str,
        user_message: str,
    ) -> Optional[str]:
        """
        Call Ollama with exponential backoff retry.
        Returns failure on total failure.
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "format": "json",       # Ollama structured output mode
        }

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug(f"Ollama call attempt {attempt}/{self.max_retries}")
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(
                        f"{self.base_url}/api/chat",
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    # Ollama wraps response in message.content
                    content = data.get("message", {}).get("content", "")
                    if content:
                        logger.debug(f"Ollama responded on attempt {attempt}")
                        return content

                    logger.warning(f"Empty content from Ollama on attempt {attempt}")

            except httpx.TimeoutException:
                logger.warning(f"Ollama timeout on attempt {attempt}")
            except httpx.HTTPStatusError as e:
                logger.error(f"Ollama HTTP error {e.response.status_code} on attempt {attempt}")
            except Exception as e:
                logger.error(f"Unexpected Ollama error on attempt {attempt}: {e}")

            if attempt < self.max_retries:
                wait = 2 ** attempt   # 2s, 4s, 8s …
                logger.info(f"Retrying in {wait}s…")
                time.sleep(wait)

        return None

    # ── response parsing ──────────────────────

    @staticmethod
    def _parse_llm_response(raw: str, original_chunk: str) -> dict:
        """
        Safely parse the LLM JSON response.
        Falls back gracefully if JSON is malformed.
        """
        # Strip markdown fences if model wrapped output anyway
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Try to extract JSON object from mixed response
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                try:
                    parsed = json.loads(text[start:end])
                except json.JSONDecodeError:
                    logger.error("Could not parse LLM JSON — using fallback.")
                    return OllamaClient._fallback_response(original_chunk)
            else:
                logger.error("No JSON object found in LLM response — using fallback.")
                return OllamaClient._fallback_response(original_chunk)

        # Validate required keys; fill missing ones safely
        return {
            "cleaned_text": parsed.get("cleaned_text", original_chunk),
            "detected_names": parsed.get("detected_names", []),
            "corrected_names": parsed.get("corrected_names", {}),
            "uncertain_flags": parsed.get("uncertain_flags", []),
            "confidence_score": float(parsed.get("confidence_score", 0.5)),
        }

    @staticmethod
    def _fallback_response(original_chunk: str) -> dict:
        """
        Safe fallback when LLM is unavailable or response is unparseable.
        Routes transcript to human review.
        """
        return {
            "cleaned_text": original_chunk,   # Return original unchanged
            "detected_names": [],
            "corrected_names": {},
            "uncertain_flags": ["LLM_UNAVAILABLE — full chunk needs human review"],
            "confidence_score": 0.0,
        }
