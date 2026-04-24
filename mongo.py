"""
mongo.py — MongoDB connection, collection access, and document schemas.

All schema definitions use plain dicts (no ODM) to keep dependencies minimal.
Indexes are created on first connection.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

import yaml
from pymongo import MongoClient, ASCENDING, TEXT
from pymongo.collection import Collection
from pymongo.database import Database

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    import os
    from dotenv import load_dotenv
    load_dotenv()  # Load .env file automatically
    
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
        
    env_uri = os.getenv("MONGO_URI")
    if env_uri:
        cfg["mongodb"]["uri"] = env_uri
        
    return cfg


# ─────────────────────────────────────────────
# MongoDB connection (singleton pattern)
# ─────────────────────────────────────────────

_client: Optional[MongoClient] = None
_db: Optional[Database] = None


def get_db(config_path: str = "config.yaml") -> Database:
    global _client, _db
    if _db is None:
        cfg = load_config(config_path)
        uri = cfg["mongodb"]["uri"]
        db_name = cfg["mongodb"]["db_name"]
        _client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        _db = _client[db_name]
        _ensure_indexes(_db, cfg["mongodb"]["collections"])
        logger.info(f"Connected to MongoDB: {uri} / {db_name}")
    return _db


def get_collection(name: str, config_path: str = "config.yaml") -> Collection:
    db = get_db(config_path)
    cfg = load_config(config_path)
    col_name = cfg["mongodb"]["collections"].get(name, name)
    return db[col_name]


# ─────────────────────────────────────────────
# Index setup
# ─────────────────────────────────────────────

def _drop_unique_index_if_exists(col, index_name: str):
    """
    Safely drop a named index.  Used to remove any legacy unique compound
    indexes that would block multiple documents per resident/date.
    No-ops silently if the index does not exist.
    """
    try:
        existing = {idx["name"] for idx in col.list_indexes()}
        if index_name in existing:
            col.drop_index(index_name)
            logger.info(f"Dropped legacy unique index '{index_name}' from '{col.name}'")
    except Exception as e:
        logger.warning(f"Could not drop index '{index_name}' from '{col.name}': {e}")


def _ensure_indexes(db: Database, collections: dict):
    # ── transcripts ──────────────────────────────────────────────────────────
    transcripts = db[collections["transcripts"]]
    transcripts.create_index([("patient_id", ASCENDING), ("timestamp", ASCENDING)])
    transcripts.create_index([("status", ASCENDING)])

    # ── corrected_transcripts ────────────────────────────────────────────────
    corrected = db[collections["corrected"]]
    corrected.create_index([("transcript_id", ASCENDING)])
    corrected.create_index([("needs_review", ASCENDING)])

    # ── name_memory  (canonical IS unique — intentional) ────────────────────
    db[collections["name_memory"]].create_index(
        [("canonical", ASCENDING)], unique=True
    )

    # ── review_queue ─────────────────────────────────────────────────────────
    db[collections["review_queue"]].create_index([("status", ASCENDING)])
    db[collections["review_queue"]].create_index([("created_at", ASCENDING)])

    # ── dailyprogressnotes ───────────────────────────────────────────────────
    # Multiple entries per resident per day are valid (e.g. morning + evening
    # notes, different nurses).  Drop any legacy unique compound index that
    # would wrongly block them, then create a plain lookup index instead.
    dpn_col_name = collections.get("dailyprogressnotes", "dailyprogressnotes")
    dpn = db[dpn_col_name]
    for legacy in ("residentName_1_date_1", "residentname_1_date_1"):
        _drop_unique_index_if_exists(dpn, legacy)
    dpn.create_index([("residentName", ASCENDING), ("date", ASCENDING)])
    dpn.create_index([("status", ASCENDING)])
    dpn.create_index([("date", ASCENDING)])

    # ── staffhandovers ───────────────────────────────────────────────────────
    # Same reasoning: multiple handovers on one date are normal.
    sh_col_name = collections.get("staffhandovers", "staffhandovers")
    sh = db[sh_col_name]
    for legacy in ("date_1", "date_1_shift_1"):
        _drop_unique_index_if_exists(sh, legacy)
    sh.create_index([("date", ASCENDING)])
    sh.create_index([("status", ASCENDING)])

    # ── residentinjuries ─────────────────────────────────────────────────────
    ri_col_name = collections.get("residentinjuries", "residentinjuries")
    ri = db[ri_col_name]
    _drop_unique_index_if_exists(ri, "residentName_1_date_1")
    ri.create_index([("residentName", ASCENDING), ("date", ASCENDING)])
    ri.create_index([("status", ASCENDING)])

    # ── customrecords ────────────────────────────────────────────────────────
    cr_col_name = collections.get("customrecords", "customrecords")
    cr = db[cr_col_name]
    _drop_unique_index_if_exists(cr, "residentName_1_date_1")
    cr.create_index([("residentName", ASCENDING), ("date", ASCENDING)])
    cr.create_index([("status", ASCENDING)])

    # ── contextterms — context dictionary ────────────────────────────────────
    # Indexes cover the core pipeline scope query (status + layer + org/cms/template)
    # and the Admin search UI (text index on term fields).
    ctx_col_name = collections.get("contextterms", "contextterms")
    ctx = db[ctx_col_name]
    ctx.create_index([("status", ASCENDING), ("layer", ASCENDING)])
    ctx.create_index([("organizationId", ASCENDING), ("status", ASCENDING)])
    ctx.create_index([("cmsId", ASCENDING), ("status", ASCENDING)])
    ctx.create_index([("templateId", ASCENDING), ("status", ASCENDING)])
    ctx.create_index(
        [("misheardTerm", TEXT), ("correctTerm", TEXT), ("termName", TEXT)],
        name="contextterms_text_search",
    )

    # ── pending_corrections — nurse corrections awaiting Admin review ─────────
    pc = db["pending_corrections"]
    pc.create_index([("status", ASCENDING), ("organization_id", ASCENDING)])
    pc.create_index([("created_at", ASCENDING)])

    logger.info("MongoDB indexes ensured.")


# ─────────────────────────────────────────────
# SCHEMA HELPERS
# Each function returns a dict ready to insert.
# ─────────────────────────────────────────────

def transcript_schema(
    raw_text: str,
    patient_id: Optional[str] = None,
    source: str = "whisper",
    metadata: Optional[dict] = None,
) -> dict:
    """
    Schema for raw Whisper transcript documents.

    Collection: transcripts
    Status flow: pending → processing → done | error
    """
    return {
        "raw_text": raw_text,
        "patient_id": patient_id,
        "source": source,
        "status": "pending",           # pending | processing | done | error
        "timestamp": datetime.now(timezone.utc),
        "metadata": metadata or {},
    }


def corrected_transcript_schema(
    transcript_id: str,
    cleaned_text: str,
    reviewed_text: Optional[str] = None,
    name_corrections: Optional[dict] = None,
    uncertain_flags: Optional[list] = None,
    confidence_score: Optional[float] = None,
    needs_review: bool = False,
) -> dict:
    """
    Schema for LLM-corrected transcript output.

    Collection: corrected_transcripts
    """
    return {
        "transcript_id": transcript_id,     # References transcripts._id
        "cleaned_text": cleaned_text,
        "reviewed_text": reviewed_text,     # Set after human approval
        "name_corrections": name_corrections or {},
        "uncertain_flags": uncertain_flags or [],
        "confidence_score": confidence_score,
        "needs_review": needs_review,
        "review_status": "pending" if needs_review else "auto_approved",
        # review_status: pending | approved | rejected
        "created_at": datetime.now(timezone.utc),
        "reviewed_at": None,
    }


def name_memory_schema(
    canonical: str,
    variations: Optional[list] = None,
    frequency: int = 1,
    validated: bool = False,
) -> dict:
    """
    Schema for the persistent name memory dictionary.

    Collection: name_memory
    - canonical: the accepted correct spelling
    - variations: list of phonetic/spelling variants seen in transcripts
    - validated: True if a human has confirmed this mapping
    """
    return {
        "canonical": canonical,
        "variations": variations or [],
        "frequency": frequency,
        "validated": validated,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }


def review_queue_schema(
    transcript_id: str,
    corrected_id: str,
    review_type: str,           # "name" | "text"
    original: str,
    suggested: str,
    context: Optional[str] = None,
) -> dict:
    """
    Schema for items placed in the human review queue.

    Collection: review_queue
    review_type:
        "name"  → a single name correction needs approval
        "text"  → a full transcript chunk needs approval
    Status flow: pending → approved | rejected
    """
    return {
        "transcript_id": transcript_id,
        "corrected_id": corrected_id,
        "review_type": review_type,
        "original": original,
        "suggested": suggested,
        "context": context,
        "status": "pending",            # pending | approved | rejected
        "reviewer_note": None,
        "created_at": datetime.now(timezone.utc),
        "resolved_at": None,
    }
