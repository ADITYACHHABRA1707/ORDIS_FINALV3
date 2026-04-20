"""
name_memory.py — Step 4: Name detection + persistent memory system.

Features:
- Fuzzy string matching (RapidFuzz)
- Phonetic matching (Soundex via jellyfish)
- MongoDB-backed name dictionary
- Auto-insert new names with validation flag
- Name correction cache for the session

Live-seeded names (from nurses/patients collections) are always validated=True
and will never be downgraded — they are the source of truth.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

import jellyfish
from rapidfuzz import fuzz, process as rf_process
from pymongo.errors import DuplicateKeyError

from mongo import get_collection, name_memory_schema

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Similarity thresholds
# ─────────────────────────────────────────────

FUZZY_THRESHOLD = 85        # RapidFuzz ratio threshold (0–100)
PHONETIC_MATCH = True       # Also use Soundex phonetic matching


# ─────────────────────────────────────────────
# Name Memory Manager
# ─────────────────────────────────────────────

class NameMemoryManager:
    """
    Manages the persistent name dictionary in MongoDB.

    Responsibilities:
    - Given a detected name, find its canonical form (or flag as new)
    - Update frequency counts
    - Add new names with validated=False (queued for human review)
      UNLESS the name was seeded from the live nurse/patient DB (validated=True)
    - Provide the full names dict for LLM prompt injection
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.col = get_collection("name_memory", config_path)
        self._session_cache: dict[str, str] = {}   # name → canonical (per-run cache)

    # ── public API ────────────────────────────

    def resolve_names(self, detected_names: list[str]) -> dict:
        """
        Given a list of raw names detected by the LLM:
        1. Match each to a canonical form if found (fuzzy + phonetic)
        2. Return dict: { raw_name: canonical_name }
        3. Add unmatched names to DB (needs human validation)
           — UNLESS they are already validated (live roster names).

        Returns: { "Jon": "John", "Arav": "Aarav", "NewName": "NewName" }
        """
        resolution = {}
        for raw in detected_names:
            if not raw or not raw.strip():
                continue
            raw_clean = raw.strip()
            canonical = self._resolve_single(raw_clean)
            resolution[raw_clean] = canonical
        return resolution

    def get_names_for_prompt(self) -> dict:
        """
        Return the full name memory as a compact dict for LLM prompt injection.
        Format: { "canonical": ["variant1", "variant2"], ... }

        Validated (live roster) names are always included.
        """
        docs = list(self.col.find({}, {"canonical": 1, "variations": 1, "_id": 0}))
        return {d["canonical"]: d.get("variations", []) for d in docs}

    def add_variation(self, canonical: str, variation: str):
        """
        Add a new variation to an existing canonical name entry.
        Safe to call for live-seeded entries — does not affect validated flag.
        """
        if canonical == variation:
            return
        self.col.update_one(
            {"canonical": canonical},
            {
                "$addToSet": {"variations": variation},
                "$inc": {"frequency": 1},
                "$set": {"updated_at": datetime.now(timezone.utc)},
            },
        )
        logger.debug(f"Added variation '{variation}' → '{canonical}'")

    def mark_validated(self, canonical: str):
        """Human (or live seed) has confirmed this canonical name entry."""
        self.col.update_one(
            {"canonical": canonical},
            {"$set": {"validated": True, "updated_at": datetime.now(timezone.utc)}},
        )
        logger.info(f"Name '{canonical}' marked as validated.")

    def get_unvalidated(self) -> list[dict]:
        """Return all name entries not yet validated by a human (or live seed)."""
        docs = list(self.col.find({"validated": False}))
        for d in docs:
            d["_id"] = str(d["_id"])
        return docs

    def update_canonical(self, old_canonical: str, new_canonical: str):
        """
        Human overrides the canonical form.
        Moves old canonical to variations list.

        Note: Will NOT update live-seeded validated entries unless a human
        explicitly calls this endpoint — protecting nurse/patient roster integrity.
        """
        existing = self.col.find_one({"canonical": old_canonical})
        if existing and existing.get("validated"):
            logger.warning(
                f"update_canonical called on validated entry '{old_canonical}'. "
                f"Proceeding as this is an explicit human override."
            )
        self.col.update_one(
            {"canonical": old_canonical},
            {
                "$set": {
                    "canonical": new_canonical,
                    "validated": True,
                    "updated_at": datetime.now(timezone.utc),
                },
                "$addToSet": {"variations": old_canonical},
            },
        )
        # Invalidate cache
        self._session_cache = {
            k: (new_canonical if v == old_canonical else v)
            for k, v in self._session_cache.items()
        }
        logger.info(f"Canonical updated: '{old_canonical}' → '{new_canonical}'")

    # ── internal matching ─────────────────────

    def _resolve_single(self, raw: str) -> str:
        """
        Try to match raw name against existing DB entries.

        Resolution order:
          1. Session cache (fastest)
          2. Exact canonical match in DB
          3. Known variation match in DB
          4. RapidFuzz fuzzy match against all canonicals
          5. Soundex phonetic match against all canonicals
          6. Insert as new unvalidated name (human review needed)

        Live-seeded nurse/patient names will typically resolve at step 2, 3,
        or 4 — preventing mis-spellings from being stored as new canonicals.
        """
        # 1. Session cache hit
        if raw in self._session_cache:
            return self._session_cache[raw]

        # 2. Exact match in DB
        doc = self.col.find_one({"canonical": raw})
        if doc:
            self._bump_frequency(raw)
            self._session_cache[raw] = raw
            return raw

        # 3. Check if raw is already a known variation
        doc = self.col.find_one({"variations": raw})
        if doc:
            canonical = doc["canonical"]
            self._bump_frequency(canonical)
            self._session_cache[raw] = canonical
            logger.info(f"Name '{raw}' resolved via variation → '{canonical}'")
            return canonical

        # 4. Fuzzy match against all canonicals
        #    Validated (live roster) names are included and will win on high score
        all_names = [d["canonical"] for d in self.col.find({}, {"canonical": 1})]
        if all_names:
            match_result = rf_process.extractOne(
                raw, all_names, scorer=fuzz.ratio
            )
            match, score, _ = match_result if match_result else (None, 0, None)

            if match and score >= FUZZY_THRESHOLD:
                self.add_variation(match, raw)
                self._session_cache[raw] = match
                logger.info(
                    f"Name '{raw}' fuzzy-matched → '{match}' (score={score})"
                )
                return match

            # 5. Phonetic (Soundex) match
            if PHONETIC_MATCH:
                raw_soundex = jellyfish.soundex(raw)
                for candidate in all_names:
                    if jellyfish.soundex(candidate) == raw_soundex:
                        self.add_variation(candidate, raw)
                        self._session_cache[raw] = candidate
                        logger.info(
                            f"Name '{raw}' phonetic-matched → '{candidate}' "
                            f"(Soundex={raw_soundex})"
                        )
                        return candidate

        # 6. Truly new name — insert marked for human validation
        #    (Live-seeded names never reach here because they are already in DB
        #     at steps 2 or 3.)
        self._insert_new_name(raw)
        self._session_cache[raw] = raw
        logger.info(f"New name detected and inserted: '{raw}' (awaiting validation)")
        return raw

    def _insert_new_name(self, name: str):
        """
        Insert a brand-new name into the memory DB.
        Always inserts with validated=False so a human can review it.

        If the name already exists (e.g. seeded from live roster), this
        just bumps the frequency counter and leaves validated unchanged.

        Uses try/except around insert_one to handle the race condition where
        two pipeline tasks processing same-date transcripts both pass the
        find_one check simultaneously and both attempt to insert the same
        canonical name — which would otherwise throw a DuplicateKeyError on
        the unique `canonical` index and surface as a 500.
        """
        existing = self.col.find_one({"canonical": name})
        if existing:
            self._bump_frequency(name)
            return
        try:
            doc = name_memory_schema(canonical=name, validated=False)
            self.col.insert_one(doc)
        except DuplicateKeyError:
            # Another concurrent pipeline task inserted this name first — safe to ignore.
            # Just bump frequency so the count stays accurate.
            logger.debug(
                f"_insert_new_name: concurrent insert for '{name}' — bumping frequency."
            )
            self._bump_frequency(name)

    def _bump_frequency(self, canonical: str):
        self.col.update_one(
            {"canonical": canonical},
            {
                "$inc": {"frequency": 1},
                "$set": {"updated_at": datetime.now(timezone.utc)},
            },
        )
