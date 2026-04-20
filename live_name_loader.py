"""
live_name_loader.py — Live name seeding from nurses + patients collections.

Pulls the ground-truth roster of nurses and patients directly from MongoDB,
seeds them into name_memory (validated=True, so they are never overwritten),
and builds the known_names dict that is injected into every LLM prompt.

This runs:
  1. Once on pipeline startup  (seed_into_name_memory)
  2. Before every document correction (_process_one in pipeline.py)

Why both?
  - Startup seed: makes fuzzy + phonetic matching in NameMemoryManager work
    against the full roster immediately.
  - Per-doc injection: gives the LLM the exact canonical spellings so it can
    fix "nrs sahra" → "Sarah", "jon smth" → "John Smith" etc.
"""

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from pymongo.errors import DuplicateKeyError

from mongo import get_collection

if TYPE_CHECKING:
    from name_memory import NameMemoryManager

logger = logging.getLogger(__name__)


class LiveNameLoader:
    """
    Reads nurses and patients from MongoDB and exposes them for:
      - LLM prompt injection  (get_all_names_for_prompt)
      - name_memory seeding   (seed_into_name_memory)
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.nurses_col  = get_collection("nurses",   config_path)
        self.patients_col = get_collection("patients", config_path)

    # ── public API ────────────────────────────────────────────────────────────

    def get_nurse_entries(self) -> list[dict]:
        """
        Returns a list of nurse name entries, each with:
          full_name   : "Sarah Johnson"   (canonical — used as dict key)
          first_name  : "Sarah"
          last_name   : "Johnson"
          nurse_id    : "NURSE-xxx"  (for logging only)
        """
        entries = []
        for doc in self.nurses_col.find(
            {},
            {"firstName": 1, "lastName": 1, "nurseId": 1, "status": 1},
        ):
            first = (doc.get("firstName") or "").strip().title()
            last  = (doc.get("lastName")  or "").strip().title()
            if not first:
                continue
            full = f"{first} {last}".strip()
            entries.append({
                "full_name":  full,
                "first_name": first,
                "last_name":  last,
                "nurse_id":   doc.get("nurseId", ""),
                "role":       "nurse",
            })
        logger.debug(f"LiveNameLoader: loaded {len(entries)} nurse(s) from DB")
        return entries

    def get_patient_entries(self) -> list[dict]:
        """
        Returns a list of patient name entries, each with:
          full_name  : "William Oak"
          patient_id : "ORDIVIE0001"
        """
        entries = []
        for doc in self.patients_col.find(
            {},
            {"name": 1, "patientIdentifier": 1},
        ):
            name = (doc.get("name") or "").strip().title()
            if not name:
                continue
            entries.append({
                "full_name":   name,
                "patient_id":  doc.get("patientIdentifier", ""),
                "role":        "patient",
            })
        logger.debug(f"LiveNameLoader: loaded {len(entries)} patient(s) from DB")
        return entries

    def get_all_names_for_prompt(self) -> dict:
        """
        Returns the combined name dict for LLM prompt injection.

        Format expected by OllamaClient._build_user_message:
            {
              "Sarah Johnson": ["Sarah", "Johnson"],
              "William Oak":   ["William"],
              ...
            }

        The LLM uses this to fix mishearings like:
          "nrs sahra johnsn" → "Sarah Johnson"
          "william ok"       → "William Oak"
        """
        known: dict[str, list[str]] = {}

        for entry in self.get_nurse_entries():
            full = entry["full_name"]
            parts = [p for p in [entry["first_name"], entry["last_name"]] if p]
            known[full] = parts

        for entry in self.get_patient_entries():
            full = entry["full_name"]
            parts = full.split()
            known[full] = parts

        logger.info(
            f"LiveNameLoader: {len(known)} canonical names ready for prompt injection"
        )
        return known

    def seed_into_name_memory(self, name_mgr: "NameMemoryManager") -> int:
        """
        Seeds all nurse + patient names into name_memory collection,
        marking each as validated=True (source of truth — never auto-overwrite).

        Also adds first/last name as known variations so phonetic + fuzzy
        matching resolves partial mentions (e.g. "Sarah" → "Sarah Johnson").

        Returns the number of names seeded.
        """
        seeded = 0

        all_entries = self.get_nurse_entries() + self.get_patient_entries()

        for entry in all_entries:
            full = entry["full_name"]
            if not full:
                continue

            existing = name_mgr.col.find_one({"canonical": full})
            if existing:
                # Already in DB — just ensure it's validated and bump
                if not existing.get("validated"):
                    name_mgr.mark_validated(full)
                    logger.debug(f"LiveNameLoader: validated existing '{full}'")
            else:
                # Insert as a new validated canonical.
                # Wrap in try/except: if two processes seed simultaneously
                # (e.g. two same-date transcripts triggering startup seeds),
                # the second insert would hit the unique `canonical` index and
                # raise a DuplicateKeyError — caught here and handled gracefully.
                from mongo import name_memory_schema
                try:
                    doc = name_memory_schema(canonical=full, validated=True)
                    name_mgr.col.insert_one(doc)
                    logger.info(f"LiveNameLoader: seeded '{full}' into name_memory")
                    seeded += 1
                except DuplicateKeyError:
                    # Concurrent seed already inserted this name — just ensure validated=True.
                    logger.debug(
                        f"LiveNameLoader: concurrent seed for '{full}' — ensuring validated."
                    )
                    name_mgr.mark_validated(full)

            # Register first + last as variations for partial-mention resolution
            for part in [entry.get("first_name", ""), entry.get("last_name", "")]:
                if part and part != full:
                    name_mgr.add_variation(full, part)

        logger.info(
            f"LiveNameLoader: seed complete — {seeded} new name(s) added, "
            f"{len(all_entries) - seeded} already existed."
        )
        return seeded

    def get_summary(self) -> dict:
        """Return counts for health/status endpoints."""
        return {
            "nurses":   self.nurses_col.count_documents({}),
            "patients": self.patients_col.count_documents({}),
        }
