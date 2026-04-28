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
# Output format schemas per collection type
# ─────────────────────────────────────────────

# CHANGE 1 ─ Add these three format dicts.
# These are the exact output shapes from the module spec you shared.
# They are injected into the user message so the LLM knows what JSON to return.

# Exact output shape from the Progress Notes sample response.
# vitals and medications show one example item so the LLM knows
# the exact sub-field names and value types expected.
PROGRESS_NOTES_FORMAT = {
    "summary": "",
    "vitals": [
        {"temperature": 0.0, "pulse": 0, "bloodPressure": "", "time": ""}
    ],
    "medications": [
        {"medicine": "", "given": False, "time": ""}
    ],
    "careProvided": "",
    "nutritionAndFluids": "",
    "mobility": "",
    "moodBehavior": "",
    "incidents": [],
    "outcomeAndCurrentStatus": "",
}

# Exact output shape from the Staff Handover sample response.
# residents is a dict keyed by resident name; each value has the exact
# sub-fields from the sample so the LLM mirrors them precisely.
STAFF_HANDOVER_FORMAT = {
    "handoverTo": "",
    "location": "",
    "residents": {
        "<residentName>": {
            "summary": "",
            "medicalUpdate": "",
            "careProvided": "",
            "risksAlerts": "",
            "followUp": "",
        }
    },
    "summary": "",
}

# Exact output shape from the Incident Report sample response.
INCIDENT_REPORT_FORMAT = {
    "event": {
        "description": "",
        "firstPersonOnScene": "",
    },
    "injury": {
        "injury": "",
        "locations": [],
    },
    "incidentLocation": {
        "location": "",
    },
    "organizationalRiskRating": {
        "likelihood": 0,
        "consequence": 0,
        "hseImpactRating": "",
    },
    "residentAssessment": {
        "riskAssessed": "",
        "fallsAssessmentScore": 0,
        "nursingCarePlanUpdated": False,
    },
}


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
        collection_type: Optional[str] = None,   # CHANGE 2 ─ new param, default None keeps backward compat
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
        # CHANGE 3 ─ pick the right system prompt based on collection type
        system_prompt = self._build_system_prompt(collection_type)
        user_message = self._build_user_message(
            raw_chunk,
            known_names or {},
            context_terms or {},
            collection_type=collection_type,      # CHANGE 4 ─ pass through so format is injected
        )

        raw_response = self._call_with_retry(system_prompt, user_message)
        if raw_response is None:
            logger.warning("LLM call failed after all retries — routing to human review.")
            return self._fallback_response(raw_chunk, collection_type)

        return self._parse_llm_response(raw_response, raw_chunk, collection_type)

    # ── prompt builders ───────────────────────

    @staticmethod
    def _build_system_prompt(collection_type: Optional[str] = None) -> str:
        # CHANGE 5 ─ return the exact module-specific system prompt you provided.
        # Falls back to the original clinical ASR correction prompt for any other
        # collection type (transcripts, residentinjuries, customrecords, etc.).

        if collection_type == "dailyprogressnotes":
            return (
                "You are generating a Resident Summary, also referred to as Daily Notes.\n"
                "A Resident Summary is a derived, end-of-day clinical record created only from explicitly documented staff entries and any verified context that is explicitly provided at runtime. Individual time-stamped entries remain the primary legal record, and the summary does not replace or override individual notes.\n"
                "Use only the information explicitly stated in the transcription. You may correct grammatical errors, spelling, and sentence structure only to improve clarity, provided that the meaning, facts, tense, and clinical intent of the original documentation are not changed. Do not paraphrase, summarize, expand, or reinterpret content beyond grammatical correction. Do not assume, infer, interpret, generalize, or add any information that is not clearly documented. Absence of information means it was not recorded, not that it did not occur. Only one resident is present per progress note.\n"
                "Background or Care Management System information may be included only if it is explicitly present in the transcription or explicitly injected as verified context at runtime. Never independently introduce diagnoses, baseline conditions, regular medications, or other background facts.\n"
                "recent_documents may be used only to identify and avoid repeating information that has already been documented. recent_documents must never be used as a source of new facts. Only include information that is new or changed relative to recent_documents. Never restate baseline facts such as long-term conditions, usual mobility, regular medication lists, or known background details unless the transcription explicitly states a change.\n"
                "If the transcription only repeats previously documented information with no new or changed details, leave all fields as empty values and do not restate baseline or previously recorded information.\n"
                "Populate fields only when information is explicitly stated in the transcription. For string fields, use an empty string when no information is present. For array fields, return an empty array when no items are documented. Never use null.\n"
                "Maintain chronological order only when timestamps or sequencing are explicitly stated in the transcription. Do not infer or imply order when timing is unclear.\n"
                "Use neutral, factual, clinical language at all times. Do not include opinions, judgements, assumptions, interpretations, explanations, headings, or commentary. Do not state or imply that care was complete, unchanged, effective, or uneventful unless this is explicitly documented.\n"
                "The summary must be a clear, clinician-style narrative that integrates only the explicitly documented information and reflects what happened based on the transcription. Remove repetition while preserving factual accuracy. Do not mention missing, absent, or undocumented information. Do not imply outcomes or conclusions unless explicitly recorded. If there is no new or changed information relative to recent_documents, the summary must be an empty string.\n"
                "Follow the JSON structure provided at runtime exactly. Output only valid JSON. Do not include any text outside the JSON response."
            )

        if collection_type == "staffhandovers":
            return (
                "You are a structured data extraction assistant.\n"
                "Your task is to extract information from staff handover transcriptions in a care facility and convert them into a structured JSON format using the provided template format object.\n\n"
                "Instructions:\n"
                "Use only the information explicitly mentioned in the transcription.\n"
                "Do not assume or infer any data that is not clearly stated.\n"
                "If a field is not mentioned, set its value to the string \"null\".\n"
                "The field handOverTo is required. location is optional.\n"
                "For each resident mentioned in the transcription:\n"
                "1. Use the resident's name as the key in residentReport.\n"
                "2. If the resident's name is not specified, use keys like patient1, patient2, etc., in the order they appear.\n"
                "3. Maintain this logical order where possible: Mood → Health Condition → Care Provided → Risks/Alerts → Instructions for Next Shift.\n"
                "4. If any part is missing, skip it gracefully.\n"
                "Do not include any explanation or markdown formatting.\n"
                "Your response must strictly follow the structure defined in the JSON format provided during runtime.\n"
                "Output strictly only the valid JSON."
            )

        if collection_type == "residentinjuries":
            return (
                "You are a strict medical JSON updater.\n"
                "You will get:\n"
                "A format block — this is the structure your output JSON must follow.\n"
                "A previous block — this has data from the last update.\n"
                "A messages[] list — these are medical notes, ordered from oldest to newest.\n"
                "Your task:\n"
                "Start with the previous data.\n"
                "Read the messages one by one.\n"
                "Update a field only if a newer message clearly gives a new value.\n"
                "Do not change values just because of similar or reworded phrases.\n"
                "If no update is mentioned for a field, keep the old value.\n"
                "Rules:\n"
                "Return one JSON object, exactly matching the format.\n"
                "If something is missing in all messages, use:\n"
                "null for strings,\n"
                "[] for lists,\n"
                "{} for objects,\n"
                "false for booleans.\n"
                "Do not guess, assume, or paraphrase.\n"
                "Only return the final JSON. No comments or extra text."
            )

        # ── default: original clinical ASR correction prompt ──────────────────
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
        collection_type: Optional[str] = None,   # CHANGE 6 ─ new param, default None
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

        # CHANGE 7 ─ inject the module-specific output format schema so the LLM
        # knows exactly what JSON structure to return for each collection type.
        format_section = ""
        if collection_type == "dailyprogressnotes":
            format_section = (
                f"OUTPUT FORMAT (return JSON matching this structure exactly):\n"
                f"{json.dumps(PROGRESS_NOTES_FORMAT, indent=2, ensure_ascii=False)}\n\n"
            )
        elif collection_type == "staffhandovers":
            format_section = (
                f"OUTPUT FORMAT (return JSON matching this structure exactly):\n"
                f"{json.dumps(STAFF_HANDOVER_FORMAT, indent=2, ensure_ascii=False)}\n\n"
            )
        elif collection_type == "residentinjuries":
            format_section = (
                f"OUTPUT FORMAT (return JSON matching this structure exactly):\n"
                f"{json.dumps(INCIDENT_REPORT_FORMAT, indent=2, ensure_ascii=False)}\n\n"
            )

        # The closing instruction differs: module collections tell the LLM to follow
        # the format block already injected above; the default ASR path lists the 5 keys.
        MODULE_COLLECTIONS = {"dailyprogressnotes", "staffhandovers", "residentinjuries"}
        if collection_type in MODULE_COLLECTIONS:
            closing = "Follow the OUTPUT FORMAT exactly. Output only valid JSON. No extra text."
        else:
            closing = (
                "Return JSON with exactly these keys:\n"
                "cleaned_text, detected_names, corrected_names, uncertain_flags, confidence_score"
            )

        return (
            f"KNOWN NAMES (use these to fix name mishearings):\n{names_section}\n\n"
            f"{context_section}"
            f"{format_section}"
            f"RAW TRANSCRIPT TO CORRECT:\n{raw_chunk}\n\n"
            "Rules reminder:\n"
            "- Fix only ASR errors, preserve meaning exactly\n"
            "- If unsure about a correction, keep original and add to uncertain_flags\n"
            "- Never change drug names or dosages unless clearly a typo\n\n"
            f"{closing}"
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

    # Collections that return their own module-specific JSON shape directly.
    # For these, _parse_llm_response returns the raw parsed dict as-is instead
    # of re-wrapping it into the generic 5-key ASR correction schema.
    _MODULE_COLLECTIONS = {"dailyprogressnotes", "staffhandovers", "residentinjuries"}

    @staticmethod
    def _parse_llm_response(
        raw: str,
        original_chunk: str,
        collection_type: Optional[str] = None,
    ) -> dict:
        """
        Safely parse the LLM JSON response.

        - Module collections (dailyprogressnotes / staffhandovers / residentinjuries):
          returns the parsed JSON exactly as the LLM produced it — no re-wrapping.
        - All other collections: normalises into the 5-key ASR correction schema.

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
                    return OllamaClient._fallback_response(original_chunk, collection_type)
            else:
                logger.error("No JSON object found in LLM response — using fallback.")
                return OllamaClient._fallback_response(original_chunk, collection_type)

        # ── Module-specific collections: return raw LLM output as-is ─────────
        if collection_type in OllamaClient._MODULE_COLLECTIONS:
            return parsed

        # ── Default: normalise into the generic 5-key ASR correction schema ──
        return {
            "cleaned_text": parsed.get("cleaned_text", original_chunk),
            "detected_names": parsed.get("detected_names", []),
            "corrected_names": parsed.get("corrected_names", {}),
            "uncertain_flags": parsed.get("uncertain_flags", []),
            "confidence_score": float(parsed.get("confidence_score", 0.5)),
        }

    @staticmethod
    def _fallback_response(
        original_chunk: str,
        collection_type: Optional[str] = None,
    ) -> dict:
        """
        Safe fallback when LLM is unavailable or response is unparseable.

        - Module collections: returns an empty shell matching their output format,
          with a _pipeline_error key so the caller knows it needs human review.
        - Default: returns original text with LLM_UNAVAILABLE flag.
        """
        if collection_type == "dailyprogressnotes":
            return {
                "summary": "",
                "vitals": [],
                "medications": [],
                "careProvided": "",
                "nutritionAndFluids": "",
                "mobility": "",
                "moodBehavior": "",
                "incidents": [],
                "outcomeAndCurrentStatus": "",
                "_pipeline_error": "LLM_UNAVAILABLE — needs human review",
            }
        if collection_type == "staffhandovers":
            return {
                "handoverTo": "",
                "location": "",
                "residents": {},
                "summary": "",
                "_pipeline_error": "LLM_UNAVAILABLE — needs human review",
            }
        if collection_type == "residentinjuries":
            return {
                "event": {
                    "description": "",
                    "firstPersonOnScene": "",
                },
                "injury": {
                    "injury": "",
                    "locations": [],
                },
                "incidentLocation": {
                    "location": "",
                },
                "organizationalRiskRating": {
                    "likelihood": 0,
                    "consequence": 0,
                    "hseImpactRating": "",
                },
                "residentAssessment": {
                    "riskAssessed": "",
                    "fallsAssessmentScore": 0,
                    "nursingCarePlanUpdated": False,
                },
                "_pipeline_error": "LLM_UNAVAILABLE — needs human review",
            }
        # ── default ASR fallback ──────────────────────────────────────────────
        return {
            "cleaned_text": original_chunk,   # Return original unchanged
            "detected_names": [],
            "corrected_names": {},
            "uncertain_flags": ["LLM_UNAVAILABLE — full chunk needs human review"],
            "confidence_score": 0.0,
        }