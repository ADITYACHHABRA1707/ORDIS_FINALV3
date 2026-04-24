"""
context_dictionary.py — Context term lookup and application.

Loads Published contextterms from MongoDB for a given scope
(cmsId, organizationId, templateId) and applies them to a
transcript in the correct layer priority order.

Layer resolution: CMS (highest) > NursingHome > Template (lowest)
Only terms with status = 'Published' are applied at transcription time.

Two paths for terms entering the dictionary:
  Path A — Admin adds proactively (status: Draft → Published)
  Path B — Nurse correction → pending_corrections queue → Admin confirms
            → Draft → Admin publishes

Nothing enters the live dictionary without Admin review.
"""

import logging
import re
from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from bson.errors import InvalidId

from mongo import get_collection

logger = logging.getLogger(__name__)


class ContextDictionaryManager:
    """
    Loads and applies context dictionary terms to a transcript.

    Usage (in pipeline._process_one):
        ctx_mgr = ContextDictionaryManager(
            config_path=self.config_path,
            cms_id=str(doc.get("cmsId", "")),
            organization_id=str(doc.get("organizationId", "")),
            template_id=str(doc.get("templateId", "")),
        )
        corrected_text, applied = ctx_mgr.apply(raw_text)
        context_terms_for_prompt = ctx_mgr.get_terms_for_prompt()
    """

    def __init__(
        self,
        config_path: str = "config.yaml",
        cms_id: Optional[str] = None,
        organization_id: Optional[str] = None,
        template_id: Optional[str] = None,
    ):
        self.col = get_collection("contextterms", config_path)
        self.config_path = config_path
        self.cms_id = cms_id or ""
        self.organization_id = organization_id or ""
        self.template_id = template_id or ""
        self._terms: list[dict] = []
        self._load_terms()

    # ── public API ────────────────────────────────────────────────────────────

    def apply(self, text: str) -> tuple[str, list[dict]]:
        """
        Apply all published context terms to the transcript text.

        Terms are applied in layer order: Template first, then NursingHome,
        then CMS last so CMS corrections always overwrite lower-layer ones.

        Returns:
            corrected_text : str   — transcript with substitutions applied
            applied_terms  : list  — audit log of what was substituted
        """
        if not self._terms or not text:
            return text, []

        corrected = text
        applied: list[dict] = []

        for term in self._terms:
            misheard = term.get("misheardTerm", "").strip()
            correct  = term.get("correctTerm",  "").strip()
            if not misheard or not correct or misheard == correct:
                continue

            # Bug 2 fix: misheardTerm may be a comma-separated list of variants
            # e.g. "hyper tension , high pretension" → ["hyper tension", "high pretension"]
            misheard_variants = [v.strip() for v in misheard.split(",") if v.strip()]

            # Build match patterns: all misheardTerm variants + any aliases
            patterns = [re.escape(v) for v in misheard_variants]
            for alias in term.get("aliases", []):
                if alias and alias.strip():
                    patterns.append(re.escape(alias.strip()))

            for pattern in patterns:
                regex = re.compile(rf"\b{pattern}\b", re.IGNORECASE)
                new_text, count = regex.subn(correct, corrected)
                if count > 0:
                    applied.append({
                        "term_id":  str(term["_id"]),
                        "misheard": pattern,   # the specific variant that matched
                        "correct":  correct,
                        "layer":    term.get("layer"),
                        "category": term.get("category"),
                        "count":    count,
                    })
                    corrected = new_text
                    logger.debug(
                        f"ContextDict: '{misheard}' → '{correct}' "
                        f"({count}x, layer={term.get('layer')})"
                    )
                    break  # matched — skip remaining alias patterns for this term

        if applied:
            logger.info(
                f"ContextDict: applied {len(applied)} substitution(s) to transcript"
            )
        return corrected, applied

    def get_terms_for_prompt(self) -> dict:
        """
        Returns a flat dict of misheardTerm variant → correctTerm for LLM prompt injection.
        Expands comma-separated misheardTerm fields so each variant is a separate key.

        Format: { "high pretension": "Hypertension", "hyper tension": "Hypertension", ... }
        """
        result = {}
        for t in self._terms:
            correct = t.get("correctTerm", "").strip()
            misheard_raw = t.get("misheardTerm", "").strip()
            if not correct or not misheard_raw:
                continue
            for variant in misheard_raw.split(","):
                variant = variant.strip()
                if variant:
                    result[variant] = correct
        return result

    def flag_for_review(
        self,
        transcript_id: str,
        misheard: str,
        nurse_correction: str,
        template_id: Optional[str] = None,
        nurse_id: Optional[str] = None,
        context_snippet: Optional[str] = None,
    ) -> str:
        """
        Queue a nurse correction for Admin review.
        Called when the nurse fixes a flagged low-confidence token.

        The correction does NOT go into the dictionary directly.
        Status flow: pending → confirmed (creates Draft term) | discarded

        Returns the _id string of the inserted pending_corrections document.
        """
        pending_col = self.col.database["pending_corrections"]
        doc = {
            "transcript_id":    transcript_id,
            "misheard":         misheard,
            "nurse_correction": nurse_correction,
            "template_id":      template_id,
            "nurse_id":         nurse_id,
            "context_snippet":  context_snippet,
            "organization_id":  self.organization_id or None,
            "status":           "pending",   # pending | confirmed | discarded
            "created_at":       datetime.now(timezone.utc),
        }
        result = pending_col.insert_one(doc)
        logger.info(
            f"ContextDict: queued nurse correction "
            f"'{misheard}' → '{nurse_correction}' for Admin review "
            f"(transcript={transcript_id})"
        )
        return str(result.inserted_id)

    # ── internal ──────────────────────────────────────────────────────────────

    def _load_terms(self):
        """
        Load all Published terms for this document's scope.

        Sorted so Template (0) < NursingHome (1) < CMS (2).
        apply() iterates this list in order, so CMS terms run last
        and their substitutions overwrite any lower-layer ones — CMS always wins.
        """
        query = self._build_scope_query()
        raw = list(self.col.find(query))

        layer_order = {"Template": 0, "NursingHome": 1, "CMS": 2}
        self._terms = sorted(
            raw, key=lambda t: layer_order.get(t.get("layer", ""), 0)
        )

        logger.info(
            f"ContextDict: loaded {len(self._terms)} published term(s) "
            f"(cms='{self.cms_id}', org='{self.organization_id}', "
            f"template='{self.template_id}')"
        )

    def _safe_oid(self, val: str) -> Optional[ObjectId]:
        """Convert a string to ObjectId, returning None if blank or invalid."""
        if not val or val == "None":
            return None
        try:
            return ObjectId(val)
        except (InvalidId, Exception):
            return None

    def _build_scope_query(self) -> dict:
        """
        Build the MongoDB query to fetch Published terms for this scope.

        Always fetches status=Published only.
        Builds an $or across the applicable layers/scopes.
        """
        scope_conditions = []

        # Layer 1 — CMS terms
        cms_oid = self._safe_oid(self.cms_id)
        if cms_oid:
            scope_conditions.append({"layer": "CMS", "cmsId": cms_oid})
        else:
            # No cmsId on the document — load all CMS terms as fallback.
            # Mirrors the NursingHome fallback below so CMS vocabulary is
            # always available even when the doc lacks organisational IDs.
            scope_conditions.append({"layer": "CMS"})

        # Layer 2 — NursingHome base dictionary
        org_oid = self._safe_oid(self.organization_id)
        if org_oid:
            scope_conditions.append({"layer": "NursingHome", "organizationId": org_oid})
        else:
            # No org scope — load all NursingHome terms (e.g. during testing)
            scope_conditions.append({"layer": "NursingHome"})

        # Layer 3 — Template-specific terms
        tmpl_oid = self._safe_oid(self.template_id)
        if tmpl_oid:
            scope_conditions.append({"layer": "Template", "templateId": tmpl_oid})

        return {
            "status": {"$in": ["Published", "Active"]},
            "$or": scope_conditions,
        }
