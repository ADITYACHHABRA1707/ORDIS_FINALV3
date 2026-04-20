"""
server.py — Clinical Transcription Pipeline  ·  REST API Server
================================================================

HOW IT WORKS
------------
1. POST a document to any collection endpoint  →  saved to MongoDB immediately
2. Pipeline fires in the background            →  no manual trigger needed
3. GET the result whenever you want            →  polling or webhook

Start locally:
    uvicorn server:app --reload --port 8000

Start in Docker / GCP Cloud Run:
    uvicorn server:app --host 0.0.0.0 --port 8080

All config lives in config.yaml  (override MONGO_URI via environment variable).
"""

import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pymongo.errors import DuplicateKeyError, PyMongoError
from pydantic import BaseModel, Field

from mongo import get_db, get_collection, transcript_schema, load_config
from pipeline import pipeline_router, get_pipeline, trigger_on_save, ORDERED_COLLECTIONS
from review_api import router as review_router

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────

def _setup_logging(cfg: dict):
    log_cfg = cfg.get("logging", {})
    level    = getattr(logging, log_cfg.get("level", "INFO"))
    log_file = log_cfg.get("log_file", "output/pipeline.log")
    handlers = [logging.StreamHandler(sys.stdout)]
    try:
        import os; os.makedirs("output", exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    except Exception:
        pass
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )

cfg = load_config()
_setup_logging(cfg)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Clinical Pipeline API…")
    try:
        db = get_db()
        app.state.db = db
        logger.info("MongoDB connected.")
    except Exception as e:
        logger.error(f"MongoDB connection failed: {e}")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Clinical Transcription Pipeline",
    description=(
        "REST API for correcting Whisper medical transcripts using a local LLM. "
        "POST a document → pipeline runs automatically in the background. "
        "No CLI flags. No manual triggers."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount sub-routers
app.include_router(review_router)
app.include_router(pipeline_router)


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def _to_str_id(doc: dict) -> dict:
    if doc and "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


def _parse_oid(id_str: str) -> ObjectId:
    try:
        return ObjectId(id_str)
    except (InvalidId, Exception):
        raise HTTPException(status_code=400, detail=f"Invalid ObjectId: {id_str}")


def _run_pipeline_sync(transcript_id: str, collection: str):
    """
    Sync wrapper — called inside FastAPI BackgroundTasks (runs in a thread pool).

    IMPORTANT: asyncio.new_event_loop() must be followed by set_event_loop() so
    that any call to asyncio.get_event_loop() inside the coroutine (e.g. in
    trigger_on_save) receives the correct loop rather than the main thread's loop,
    which would raise a RuntimeError.
    """
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)          # <-- FIX: register before use
    try:
        loop.run_until_complete(trigger_on_save(transcript_id, collection))
    except Exception as e:
        logger.error(f"Background pipeline failed [{transcript_id}]: {e}", exc_info=True)
    finally:
        loop.close()
        asyncio.set_event_loop(None)      # clean up so other threads aren't affected


# ─────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:      str
    mongodb:     str
    api_version: str


class IngestResponse(BaseModel):
    success:         bool
    id:              str
    collection:      str
    pipeline_status: str
    message:         str


# ─────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Returns API health and MongoDB connectivity."""
    mongo_status = "connected"
    try:
        get_db().command("ping")
    except Exception as e:
        logger.warning(f"MongoDB health check failed: {e}")
        mongo_status = "error"
    return HealthResponse(
        status      = "ok" if mongo_status == "connected" else "degraded",
        mongodb     = mongo_status,
        api_version = app.version,
    )


# ─────────────────────────────────────────────
# Generic document ingest  (auto-triggers pipeline)
# ─────────────────────────────────────────────

ALLOWED_COLLECTIONS = {
    "transcripts",
    "dailyprogressnotes",
    "staffhandovers",
    "residentinjuries",
    "customrecords",
}


@app.post(
    "/documents/{collection}",
    response_model=IngestResponse,
    tags=["Documents"],
    summary="Save a document and auto-trigger the pipeline",
)
async def ingest_document(
    collection:       str,
    payload:          dict,
    background_tasks: BackgroundTasks,
):
    """
    Save any document to the specified collection.
    The pipeline fires automatically in the background — no extra call needed.

    Multiple documents for the same resident on the same date are fully supported.
    Each document receives its own unique MongoDB _id.

    Supported collections:
        dailyprogressnotes | staffhandovers | residentinjuries | customrecords | transcripts

    Example:
        POST /documents/dailyprogressnotes
        { "residentName": "John Smith", "date": "2024-01-15", "text": "Morning observation..." }
        POST /documents/dailyprogressnotes
        { "residentName": "John Smith", "date": "2024-01-15", "text": "Evening observation..." }
    """
    if collection not in ALLOWED_COLLECTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Collection must be one of: {sorted(ALLOWED_COLLECTIONS)}",
        )

    # Stamp every document with status + timestamp so the pipeline can track it.
    payload.setdefault("status", "pending")
    payload.setdefault("created_at", datetime.now(timezone.utc))

    col = get_collection(collection)

    try:
        result = col.insert_one(payload)
    except DuplicateKeyError as e:
        # Only name_memory has a unique index now (on `canonical`).
        # This should not be reachable for document collections.
        logger.warning(f"Duplicate key rejected for '{collection}': {e.details}")
        raise HTTPException(
            status_code=409,
            detail=(
                f"A document with conflicting unique fields already exists in '{collection}'. "
                f"Detail: {e.details}"
            ),
        )
    except PyMongoError as e:
        logger.error(f"MongoDB insert failed for '{collection}': {e}", exc_info=True)
        raise HTTPException(
            status_code=503,
            detail=f"Database error while saving document: {str(e)}",
        )

    new_id = str(result.inserted_id)

    # Fire pipeline in background — HTTP response returns immediately
    background_tasks.add_task(_run_pipeline_sync, new_id, collection)

    logger.info(f"Ingested doc {new_id} into '{collection}' — pipeline queued.")
    return IngestResponse(
        success         = True,
        id              = new_id,
        collection      = collection,
        pipeline_status = "queued",
        message         = (
            "Document saved. Pipeline is running in the background. "
            f"Poll GET /documents/{collection}/{new_id}/result for the output."
        ),
    )


@app.get(
    "/documents/{collection}/{doc_id}",
    tags=["Documents"],
    summary="Get the original document",
)
async def get_document(collection: str, doc_id: str):
    """Fetch the original document by its ID."""
    if collection not in ALLOWED_COLLECTIONS:
        raise HTTPException(400, f"Unknown collection: {collection}")
    col = get_collection(collection)
    doc = col.find_one({"_id": _parse_oid(doc_id)})
    if not doc:
        raise HTTPException(404, "Document not found.")
    return _to_str_id(doc)


@app.get(
    "/documents/{collection}/{doc_id}/result",
    tags=["Documents"],
    summary="Get the pipeline-corrected result for a document",
)
async def get_document_result(collection: str, doc_id: str):
    """
    Fetch the corrected output for a given document.
    Returns 202 with processing status if the pipeline hasn't finished yet.
    """
    col = get_collection(collection)
    doc = col.find_one({"_id": _parse_oid(doc_id)})
    if not doc:
        raise HTTPException(404, "Document not found.")

    status = doc.get("status", "unknown")
    if status in ("pending", "processing"):
        return {
            "id":         doc_id,
            "collection": collection,
            "status":     status,
            "message":    "Pipeline is still processing. Try again shortly.",
        }

    corrected_col = get_collection("corrected")
    corrected     = corrected_col.find_one({"transcript_id": doc_id})
    return {
        "id":              doc_id,
        "collection":      collection,
        "status":          status,
        "original":        _to_str_id(doc),
        "corrected":       _to_str_id(corrected) if corrected else None,
    }


@app.get(
    "/documents/{collection}",
    tags=["Documents"],
    summary="List documents in a collection",
)
async def list_documents(
    collection: str,
    status: Optional[str] = Query(None, description="pending | processing | done | error"),
    resident_name: Optional[str] = Query(None, description="Filter by residentName"),
    date: Optional[str] = Query(None, description="Filter by date (e.g. 2024-01-15)"),
    limit:  int = Query(20, ge=1, le=100),
    skip:   int = Query(0,  ge=0),
):
    """
    List documents with optional filters.

    Multiple documents per resident per day are supported — use
    ?resident_name=John+Smith&date=2024-01-15 to list all entries for a
    specific resident on a specific date.
    """
    if collection not in ALLOWED_COLLECTIONS:
        raise HTTPException(400, f"Unknown collection: {collection}")
    col   = get_collection(collection)
    query: dict = {}
    if status:
        query["status"] = status
    if resident_name:
        query["residentName"] = resident_name
    if date:
        query["date"] = date
    docs  = list(col.find(query).skip(skip).limit(limit).sort("_id", -1))
    return [_to_str_id(d) for d in docs]


# ─────────────────────────────────────────────
# Legacy transcript routes (kept for backward compatibility)
# ─────────────────────────────────────────────

class TranscriptIngestRequest(BaseModel):
    raw_text:   str = Field(..., min_length=1)
    patient_id: Optional[str] = None
    source:     str = "whisper"
    metadata:   Optional[dict] = Field(default_factory=dict)


@app.post(
    "/transcripts/ingest",
    response_model=IngestResponse,
    tags=["Transcripts (legacy)"],
)
async def ingest_transcript(req: TranscriptIngestRequest, background_tasks: BackgroundTasks):
    """
    Legacy ingest endpoint. Prefer POST /documents/transcripts for new integrations.
    Saves a raw Whisper transcript and auto-triggers the pipeline.
    """
    col = get_collection("transcripts")
    doc = transcript_schema(
        raw_text   = req.raw_text,
        patient_id = req.patient_id,
        source     = req.source,
        metadata   = req.metadata,
    )
    result = col.insert_one(doc)
    tid    = str(result.inserted_id)

    background_tasks.add_task(_run_pipeline_sync, tid, "transcripts")

    logger.info(f"Ingested transcript {tid}")
    return IngestResponse(
        success         = True,
        id              = tid,
        collection      = "transcripts",
        pipeline_status = "queued",
        message         = (
            "Ingested. Pipeline running in background. "
            f"Poll GET /transcripts/{tid}/result for the output."
        ),
    )


@app.get("/transcripts/{transcript_id}", tags=["Transcripts (legacy)"])
async def get_transcript(transcript_id: str):
    col = get_collection("transcripts")
    doc = col.find_one({"_id": _parse_oid(transcript_id)})
    if not doc:
        raise HTTPException(404, "Not found.")
    return _to_str_id(doc)


@app.get("/transcripts/{transcript_id}/result", tags=["Transcripts (legacy)"])
async def get_corrected_result(transcript_id: str):
    col = get_collection("corrected")
    doc = col.find_one({"transcript_id": transcript_id})
    if not doc:
        raise HTTPException(404, "No corrected result yet.")
    return _to_str_id(doc)


@app.get("/transcripts", tags=["Transcripts (legacy)"])
async def list_transcripts(
    status: Optional[str] = Query(None),
    limit:  int = Query(20, ge=1, le=100),
    skip:   int = Query(0,  ge=0),
):
    col   = get_collection("transcripts")
    query = {"status": status} if status else {}
    docs  = list(col.find(query).skip(skip).limit(limit).sort("_id", -1))
    return [_to_str_id(d) for d in docs]


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    server_cfg = cfg.get("server", {})
    uvicorn.run(
        "server:app",
        host   = server_cfg.get("host", "0.0.0.0"),
        port   = server_cfg.get("port", 8080),
        reload = server_cfg.get("reload", False),
    )
