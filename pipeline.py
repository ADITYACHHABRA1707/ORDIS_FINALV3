"""
pipeline.py — Clinical pipeline orchestrator (REST-triggered only).

The pipeline is designed to be triggered exclusively via REST API calls.
There are no required CLI flags — all execution flows through FastAPI endpoints.

Collections processed (in priority order so nurse names are available first):
    staffhandovers → dailyprogressnotes → residentinjuries → customrecords

FastAPI routes (mounted in server.py):
    POST /pipeline/run                  → process next batch of pending docs
    POST /pipeline/run/{id}?collection= → process one specific document
    GET  /pipeline/status               → per-collection counts + config
"""

import asyncio
import json 
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from fastapi import APIRouter

from mongo import get_collection, corrected_transcript_schema, load_config
from text_corrector import TextCorrectionPipeline
from name_memory import NameMemoryManager
from review_api import ReviewQueueManager
from live_name_loader import LiveNameLoader          # ← NEW
from context_dictionary import ContextDictionaryManager

# ─────────────────────────────────────────────
# Fields targeted for LLM text correction (case-sensitive key match)
# ─────────────────────────────────────────────

FIELDS_TO_CORRECT = [
    # shared
    "text", "summary", "status",
    # staffhandovers
    "medicalUpdate", "careProvided", "risksAlerts", "followUp",
    # residentinjuries
    "circumstances", "immediateAction", "medicalTreatmentDetails", "injuryDetails",
    # customrecords
    "notes",
]

# Collections processed in priority order (staffhandovers first so nurse names
# are extracted and persisted before the other collections run).
ORDERED_COLLECTIONS = [
    "staffhandovers",
    "dailyprogressnotes",
    "residentinjuries",
    "customrecords",
]

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Pipeline Orchestrator
# ─────────────────────────────────────────────

class ClinicalPipeline:
    """
    Main pipeline orchestrator.

    Typical usage (called by FastAPI background tasks):
        pipeline = ClinicalPipeline()
        stats    = pipeline.run_batch()            # process pending batch
        result   = pipeline.process_single(id, collection)  # process one doc
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self.config_path = config_path
        self.batch_size = self.cfg["pipeline"]["batch_size"]
        self.confidence_threshold = self.cfg["pipeline"]["confidence_threshold"]

        self.transcripts_col = get_collection("transcripts", config_path)
        self.corrected_col   = get_collection("corrected",   config_path)

        self.corrector  = TextCorrectionPipeline(config_path)
        self.name_mgr   = NameMemoryManager(config_path)
        self.review_mgr = ReviewQueueManager(config_path)

        # ── Live name loader: nurses + patients from MongoDB ──────────────────
        self.name_loader = LiveNameLoader(config_path)
        self._seed_live_names()                         # runs once at startup
        # ─────────────────────────────────────────────────────────────────────

        logger.info("ClinicalPipeline initialised.")

    # ── startup seed ──────────────────────────────────────────────────────────

    def _seed_live_names(self):
        """
        On startup, seed every nurse + patient name from the live DB into
        name_memory (validated=True).  This ensures the fuzzy + phonetic
        matching layer in NameMemoryManager has the full roster available
        from the very first document processed.
        """
        try:
            n = self.name_loader.seed_into_name_memory(self.name_mgr)
            summary = self.name_loader.get_summary()
            logger.info(
                f"Live name seed complete — nurses={summary['nurses']}, "
                f"patients={summary['patients']}, new_entries={n}"
            )
        except Exception as e:
            logger.error(f"Live name seed failed (pipeline will continue): {e}")

    # ── public API ────────────────────────────

    def run_batch(self) -> dict:
        """
        Process one batch of pending transcripts across all managed collections.

        Returns:
            {
                "processed":        int,
                "succeeded":        int,
                "failed":           int,
                "queued_for_review": int,
                "results":          list[dict],
            }
        """
        pending = self._fetch_pending(self.batch_size)
        if not pending:
            logger.info("No pending documents — batch complete.")
            return {"processed": 0, "succeeded": 0, "failed": 0,
                    "queued_for_review": 0, "results": []}

        logger.info(f"Processing batch of {len(pending)} document(s)…")
        stats = {"processed": 0, "succeeded": 0, "failed": 0,
                 "queued_for_review": 0, "results": []}

        for doc in pending:
            transcript_id   = str(doc["_id"])
            collection_name = doc.get("_collection", "transcripts")
            try:
                result_doc = self._process_one(doc)
                stats["succeeded"] += 1
                if result_doc and result_doc.get("needs_review"):
                    stats["queued_for_review"] += 1
                if result_doc:
                    stats["results"].append(result_doc)
            except Exception as e:
                logger.error(f"[{transcript_id}] Pipeline error: {e}", exc_info=True)
                self._mark_status(transcript_id, "error", collection_name)
                stats["failed"] += 1
            stats["processed"] += 1

        logger.info(
            f"Batch complete — processed={stats['processed']}, "
            f"succeeded={stats['succeeded']}, failed={stats['failed']}, "
            f"queued_for_review={stats['queued_for_review']}"
        )
        return stats

    def process_single(
        self,
        transcript_id: str,
        collection_name: str = "transcripts",
    ) -> dict:
        """
        Process a specific document by its MongoDB _id.

        Args:
            transcript_id:   MongoDB ObjectId as string.
            collection_name: Which collection the document lives in.
        """
        col = get_collection(collection_name, self.config_path)
        doc = col.find_one({"_id": ObjectId(transcript_id)})
        if not doc:
            raise ValueError(
                f"Document {transcript_id} not found in '{collection_name}'."
            )
        doc["_collection"] = collection_name
        result_doc = self._process_one(doc)
        return {
            "transcript_id": transcript_id,
            "collection":    collection_name,
            "success":       True,
            "output":        result_doc,
        }

    # ── status helper ─────────────────────────

    def _mark_status(
        self,
        transcript_id: str,
        status: str,
        collection_name: Optional[str] = None,
    ):
        """Write status back to the correct source collection."""
        target = collection_name or "transcripts"
        col = get_collection(target, self.config_path)
        col.update_one(
            {"_id": ObjectId(transcript_id)},
            {"$set": {
                "status":     status,
                "updated_at": datetime.now(timezone.utc),
            }},
        )
        logger.debug(f"[{transcript_id}] status → {status} in '{target}'")

    # ── recursive schema processors ───────────

    def _extract_names_recursively(self, doc) -> list:
        names = []
        name_keys = {
            "residentname", "patientname", "nursename", "personincharge",
            "nurseincharge", "handoverby", "handoverto", "patient", "nurse", "name",
        }
        if isinstance(doc, dict):
            for k, v in doc.items():
                if k.lower() in name_keys and isinstance(v, str) and v.strip():
                    names.append(v.strip())
                elif k.lower() == "residents" and isinstance(v, dict):
                    for res_name, res_val in v.items():
                        names.append(res_name)
                        names.extend(self._extract_names_recursively(res_val))
                else:
                    names.extend(self._extract_names_recursively(v))
        elif isinstance(doc, list):
            for item in doc:
                names.extend(self._extract_names_recursively(item))
        return names

    def _correct_doc_recursively(
        self,
        doc,
        known_names: dict,
        transcript_id: str,
        results_accumulator: list,
        path: str = "",
        ctx_mgr=None,
        context_terms_for_prompt: dict = None,
        context_corrections_total: list = None,
    ):
        if isinstance(doc, dict):
            new_doc = {}
            for k, v in doc.items():
                if k in FIELDS_TO_CORRECT and isinstance(v, str) and len(v.strip()) > 10:

                    # Pre-correct: run regex context-term substitution before LLM.
                    # CMS terms overwrite NursingHome which overwrite Template (layer order
                    # is enforced inside ContextDictionaryManager.apply()).
                    pre_corrected = v
                    ctx_applied: list = []
                    if ctx_mgr is not None:
                        pre_corrected, ctx_applied = ctx_mgr.apply(v)
                        if ctx_applied:
                            logger.info(
                                f"[{transcript_id}] Context dict: "
                                f"{len(ctx_applied)} substitution(s) on field '{k}'"
                            )
                        if context_corrections_total is not None:
                            context_corrections_total.extend(ctx_applied)

                    # Merge ONLY names (not context terms) into known_names for the LLM
                    # Context terms go via the dedicated `context_terms` parameter so they
                    # appear under the correct "KNOWN CONTEXT TERMS" section of the prompt.
                    merged_known = {**(known_names or {})}

                    correction = self.corrector.process(
                        raw_text=pre_corrected,
                        known_names=merged_known,
                        transcript_id=f"{transcript_id}_{path}_{k}",
                        context_terms=context_terms_for_prompt or {},  # Bug 3 fix
                    )
                    name_resolutions = self.name_mgr.resolve_names(
                        correction["all_detected_names"]
                    )
                    new_doc[k] = correction["cleaned_text"]
                    new_doc[f"{k}_original"] = v
                    results_accumulator.append({
                        "field":            f"{path}.{k}".strip("."),
                        "original":         v,
                        "pre_corrected":    pre_corrected,   # after context dict, before LLM
                        "corrected":        correction["cleaned_text"],
                        "context_applied":  ctx_applied,     # which terms were substituted
                        "name_resolutions": name_resolutions,
                        "confidence":       correction["confidence_score"],
                        "flags":            correction["all_flags"],
                        "needs_review":     correction["needs_review"],
                    })
                elif isinstance(v, dict):
                    new_doc[k] = self._correct_doc_recursively(
                        v, known_names, transcript_id, results_accumulator,
                        f"{path}.{k}".strip("."),
                        ctx_mgr, context_terms_for_prompt, context_corrections_total,
                    )
                elif isinstance(v, list):
                    new_doc[k] = [
                        self._correct_doc_recursively(
                            item, known_names, transcript_id, results_accumulator,
                            f"{path}.{k}[{i}]".strip("."),
                            ctx_mgr, context_terms_for_prompt, context_corrections_total,
                        ) if isinstance(item, dict) else item
                        for i, item in enumerate(v)
                    ]
                else:
                    new_doc[k] = v
            return new_doc

        elif isinstance(doc, list):
            return [
                self._correct_doc_recursively(
                    item, known_names, transcript_id, results_accumulator,
                    f"{path}[{i}]".strip("."),
                    ctx_mgr, context_terms_for_prompt, context_corrections_total,
                ) if isinstance(item, dict) else item
                for i, item in enumerate(doc)
            ]
        return doc

    def _process_one(self, doc: dict) -> dict:
        transcript_id   = str(doc["_id"])
        collection_name = doc.get("_collection", "transcripts")

        self._mark_status(transcript_id, "processing", collection_name)
        logger.info(f"[{transcript_id}] Processing from '{collection_name}'…")

        # ── Step A: Build known_names dict ────────────────────────────────────
        #
        # Priority (later entries overwrite earlier, so highest-priority is last):
        #   1. name_memory collection  (fuzzy/phonetic corrections learned over time)
        #   2. Live nurses + patients  (ground-truth roster — always wins)
        #   3. Names found in this doc (contextual hints)
        #
        known_names: dict = {}

        # 1. name_memory (previously learned / human-validated corrections)
        try:
            nm_names = self.name_mgr.get_names_for_prompt()
            if isinstance(nm_names, dict):
                known_names.update(nm_names)
        except Exception as e:
            logger.warning(f"[{transcript_id}] name_memory fetch failed: {e}")

        # 2. Live nurses + patients from DB  ← THE KEY ADDITION
        #    These are the ground-truth spellings and must not be corrupted.
        try:
            live_names = self.name_loader.get_all_names_for_prompt()
            known_names.update(live_names)          # overwrites any conflicting entries
            logger.info(
                f"[{transcript_id}] Injected {len(live_names)} live names "
                f"(nurses + patients) into LLM prompt"
            )
        except Exception as e:
            logger.error(
                f"[{transcript_id}] Live name injection failed (pipeline continues): {e}"
            )

        # 3. Contextual names extracted from this specific document
        extracted_names = self._extract_names_recursively(doc)
        for name in extracted_names:
            if name and isinstance(name, str):
                # Only add if not already in known_names (don't overwrite DB truth)
                known_names.setdefault(name.strip(), [])

        # ── Step B: Persist nurse/staff names from staffhandovers ─────────────
        if collection_name == "staffhandovers":
            for name in extracted_names:
                if name:
                    self.name_mgr._insert_new_name(name)

        # ── Step B.5: Load context dictionary for this document's scope ───────
        #
        # Scoped by the document's own organizationId, cmsId, and templateId.
        # Only Published terms are loaded; layer priority: CMS > NursingHome > Template.
        # context_terms_for_prompt is also merged into the LLM prompt so the
        # model can fix terms it encounters in context (dual correction path).
        ctx_mgr = ContextDictionaryManager(
            config_path=self.config_path,
            cms_id=str(doc.get("cmsId", "")),
            organization_id=str(doc.get("organizationId", "")),
            template_id=str(doc.get("templateId", "")),
        )
        context_terms_for_prompt = ctx_mgr.get_terms_for_prompt()
        logger.info(
            f"[{transcript_id}] Loaded {len(context_terms_for_prompt)} "
            f"published context term(s) for prompt injection"
        )

        # ── Step C: Recurse through the document, correcting targeted fields ──
        results_accumulator: list = []
        context_corrections_total: list = []
        new_doc = self._correct_doc_recursively(
            doc, known_names, transcript_id, results_accumulator, "",
            ctx_mgr=ctx_mgr,
            context_terms_for_prompt=context_terms_for_prompt,
            context_corrections_total=context_corrections_total,
        )

        # ── Step D: Mark done, stringify _id ──────────────────────────────────
        self._mark_status(transcript_id, "done", collection_name)
        if "_id" in new_doc:
            new_doc["_id"] = str(new_doc["_id"])

        logger.info(
            f"[{transcript_id}] Done — "
            f"{len(results_accumulator)} field(s) corrected, "
            f"{len(context_corrections_total)} context term substitution(s) applied."
        )
        # Save corrected result to MongoDB
        self.corrected_col.insert_one({
            "transcript_id":          transcript_id,
            "collection":             collection_name,
            "corrected_document":     new_doc,
            "corrections_made":       results_accumulator,
            "live_names_used":        len(known_names),
            "context_terms_applied":  context_corrections_total,  # ← audit trail
            "created_at":             datetime.now(timezone.utc),
        })
        return {
            "transcript_id":         transcript_id,
            "collection":            collection_name,
            "corrected_document":    new_doc,
            "names_injected":        list(set(extracted_names)),
            "corrections_made":      results_accumulator,
            "context_terms_applied": context_corrections_total,
        }

    def _enqueue_reviews(
        self,
        transcript_id: str,
        corrected_id: str,
        raw_text: str,
        cleaned_text: str,
        flags: list,
        name_corrections: dict,
    ):
        self.review_mgr.enqueue_text_review(
            transcript_id=transcript_id,
            corrected_id=corrected_id,
            original_text=raw_text,
            cleaned_text=cleaned_text,
            flags=flags,
        )
        for original, corrected in name_corrections.items():
            if original != corrected:
                self.review_mgr.enqueue_name_review(
                    transcript_id=transcript_id,
                    corrected_id=corrected_id,
                    original_name=original,
                    suggested_name=corrected,
                )

    def _fetch_pending(self, limit: int) -> list:
        """
        Fetch unprocessed documents across all target collections.
        staffhandovers is listed first so nurse names are available early.
        Skips documents already marked done or processing.
        """
        skip_statuses = {"done", "processing"}
        all_docs: list = []

        for col_name in ORDERED_COLLECTIONS:
            col  = get_collection(col_name, self.config_path)
            docs = list(
                col.find({"status": {"$nin": list(skip_statuses)}}).limit(limit)
            )
            for d in docs:
                d["_collection"] = col_name
            all_docs.extend(docs)
            if len(all_docs) >= limit:
                break

        return all_docs[:limit]


# ─────────────────────────────────────────────
# Async trigger helpers (used by server.py BackgroundTasks)
# ─────────────────────────────────────────────

_pipeline_instance: Optional[ClinicalPipeline] = None


def get_pipeline() -> ClinicalPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = ClinicalPipeline()
    return _pipeline_instance


async def trigger_on_save(transcript_id: str, collection_name: str) -> None:
    """
    Non-blocking trigger: runs process_single in a thread-pool executor
    so the HTTP response is returned immediately to the caller.

    Typical usage in server.py:
        background_tasks.add_task(trigger_on_save, new_id, collection)
    """
    pl   = get_pipeline()
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(
            None,
            lambda: pl.process_single(transcript_id, collection_name),
        )
        logger.info(
            f"[trigger_on_save] Finished {transcript_id} from '{collection_name}'."
        )
    except Exception as e:
        logger.error(
            f"[trigger_on_save] Failed for {transcript_id} "
            f"in '{collection_name}': {e}",
            exc_info=True,
        )


# ─────────────────────────────────────────────
# FastAPI sub-router  (mounted in server.py)
# ─────────────────────────────────────────────

pipeline_router = APIRouter(prefix="/pipeline", tags=["Pipeline"])


@pipeline_router.post("/run", summary="Trigger a batch pipeline run")
async def trigger_pipeline_run():
    """
    Process the next batch of pending documents across all collections.
    Returns per-document processing statistics.
    """
    pl    = get_pipeline()
    stats = pl.run_batch()
    return {"success": True, "stats": stats}


@pipeline_router.post(
    "/run/{transcript_id}",
    summary="Process a specific document by ID",
)
async def trigger_single(
    transcript_id: str,
    collection: str = "transcripts",
):
    """
    Force-process one document by its MongoDB _id.
    Pass ?collection=staffhandovers (etc.) to target the right collection.
    """
    pl = get_pipeline()
    return pl.process_single(transcript_id, collection_name=collection)


@pipeline_router.get("/status", summary="Pipeline configuration and per-collection counts")
async def pipeline_status():
    """Return current pipeline configuration and document counts per collection."""
    pl = get_pipeline()

    collection_counts = {}
    for col_name in ORDERED_COLLECTIONS:
        col = get_collection(col_name, pl.config_path)
        collection_counts[col_name] = {
            "pending":    col.count_documents({"status": "pending"}),
            "processing": col.count_documents({"status": "processing"}),
            "done":       col.count_documents({"status": "done"}),
            "error":      col.count_documents({"status": "error"}),
        }

    review_pending = pl.review_mgr.queue_col.count_documents({"status": "pending"})

    # ── Live name roster counts ────────────────────────────────────────────────
    live_summary = {}
    try:
        live_summary = pl.name_loader.get_summary()
    except Exception:
        pass

    return {
        "collections":          collection_counts,
        "review_queue_pending": review_pending,
        "live_name_roster":     live_summary,       # ← nurses + patients counts
        "config": {
            "batch_size":            pl.batch_size,
            "confidence_threshold":  pl.confidence_threshold,
            "ollama_model":          pl.cfg["ollama"]["model"],
            "chunk_size_words":      pl.cfg["pipeline"]["chunk_size_words"],
            "ordered_collections":   ORDERED_COLLECTIONS,
            "fields_to_correct":     FIELDS_TO_CORRECT,
        },
    }


@pipeline_router.post("/reseed-names", summary="Re-seed nurse + patient names into name_memory")
async def reseed_names():
    """
    Manually re-trigger the live name seed (e.g. after adding new nurses/patients).
    Safe to call at any time — existing entries are updated, not duplicated.
    """
    pl = get_pipeline()
    try:
        n       = pl.name_loader.seed_into_name_memory(pl.name_mgr)
        summary = pl.name_loader.get_summary()
        return {
            "success":     True,
            "new_entries": n,
            "roster":      summary,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
