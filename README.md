# Clinical Transcription Pipeline — REST API

No CLI flags. No manual triggers.  
**POST a document → pipeline runs automatically → GET the result.**

---

## Quick Start (Local)

### Option A — Docker (recommended, includes MongoDB)

```bash
# 1. Start everything
docker compose up --build

# API is live at http://localhost:8000
# Docs UI at    http://localhost:8000/docs
```

### Option B — Bare Python

```bash
pip install -r requirements.txt

# MongoDB must be running locally on 27017
uvicorn server:app --reload --port 8000
```

---

## How It Works

```
POST /documents/{collection}  →  saved to MongoDB  →  pipeline fires in background
                                                    ↓
GET  /documents/{collection}/{id}/result  ←  corrected output ready
```

The response to your POST is **immediate** — the document ID comes back right away.  
The pipeline correction runs asynchronously. Poll the result endpoint until `"status": "done"`.

---

## API Reference — curl Examples

### 1. Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "mongodb": "connected", "api_version": "3.0.0"}
```

---

### 2. Save a document (pipeline auto-triggers)

#### Daily Progress Note

```bash
curl -X POST http://localhost:8000/documents/dailyprogressnotes \
  -H "Content-Type: application/json" \
  -d '{
    "residentName": "jon smith",
    "date": "2024-01-15",
    "text": "patient was givn paracetamol 500mg yestarday he say he feel dizy",
    "summary": "patient stable but complaning of dizyness"
  }'
```

#### Staff Handover

```bash
curl -X POST http://localhost:8000/documents/staffhandovers \
  -H "Content-Type: application/json" \
  -d '{
    "handoverBy": "nrs sarah",
    "handoverTo": "nrs jane",
    "medicalUpdate": "rezident in room 4 had a fal this mornin, no injry obsrvd",
    "careProvided": "wound drssing chanjed on left arm",
    "risksAlerts": "rezident is a fall risk — bed rails up at nite"
  }'
```

#### Resident Injury

```bash
curl -X POST http://localhost:8000/documents/residentinjuries \
  -H "Content-Type: application/json" \
  -d '{
    "residentName": "mary jones",
    "circumstances": "rezident slip on wet flor in bathrm",
    "immediateAction": "ice pak aplied, nurs notifyd imediatly",
    "medicalTreatmentDetails": "no fractrs detekted on xray"
  }'
```

#### Custom Record

```bash
curl -X POST http://localhost:8000/documents/customrecords \
  -H "Content-Type: application/json" \
  -d '{
    "type": "behaviour",
    "residentName": "bob white",
    "notes": "rezident was agitaed at lunch tym, refusd to eat"
  }'
```

**Response (immediate):**

```json
{
  "success": true,
  "id": "6657a1b2c3d4e5f6a7b8c9d0",
  "collection": "dailyprogressnotes",
  "pipeline_status": "queued",
  "message": "Document saved. Pipeline is running in the background. Poll GET /documents/dailyprogressnotes/6657a1b2c3d4e5f6a7b8c9d0/result for the output."
}
```

---

### 3. Check processing status

```bash
curl http://localhost:8000/documents/dailyprogressnotes/6657a1b2c3d4e5f6a7b8c9d0/result
```

**While processing:**
```json
{"id": "...", "status": "processing", "message": "Pipeline is still processing. Try again shortly."}
```

**When done:**
```json
{
  "id": "6657a1b2c3d4e5f6a7b8c9d0",
  "collection": "dailyprogressnotes",
  "status": "done",
  "original": { "text": "patient was givn paracetamol 500mg yestarday..." },
  "corrected": { "text": "Patient was given paracetamol 500 mg yesterday...", "text_original": "..." }
}
```

---

### 4. Pipeline endpoints (optional manual control)

```bash
# Process the next pending batch manually
curl -X POST http://localhost:8000/pipeline/run

# Force-process one specific document
curl -X POST "http://localhost:8000/pipeline/run/6657a1b2c3d4e5f6a7b8c9d0?collection=staffhandovers"

# Check per-collection counts and config
curl http://localhost:8000/pipeline/status
```

---

### 5. Review queue

```bash
# List items pending human review
curl http://localhost:8000/review/queue

# Approve a suggested correction
curl -X POST http://localhost:8000/review/queue/ITEM_ID/resolve \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'

# Reject and keep original
curl -X POST http://localhost:8000/review/queue/ITEM_ID/resolve \
  -H "Content-Type: application/json" \
  -d '{"approved": false, "reviewer_note": "Original was correct"}'

# Override with a custom value
curl -X POST http://localhost:8000/review/queue/ITEM_ID/resolve \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "override_value": "John Smith"}'

# List unvalidated name memory entries
curl http://localhost:8000/review/names/unvalidated

# Validate a name
curl -X POST http://localhost:8000/review/names/John/validate
```

---

### 6. List documents

```bash
# All documents in a collection
curl http://localhost:8000/documents/dailyprogressnotes

# Only done ones
curl "http://localhost:8000/documents/staffhandovers?status=done&limit=10"
```

---

## Deploy to GCP Cloud Run

```bash
# 1. Set your project
export PROJECT_ID=your-gcp-project-id
export REGION=us-central1
export SERVICE=clinical-pipeline

# 2. Build and push
gcloud builds submit --tag gcr.io/$PROJECT_ID/$SERVICE

# 3. Deploy
gcloud run deploy $SERVICE \
  --image gcr.io/$PROJECT_ID/$SERVICE \
  --region $REGION \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars MONGO_URI="mongodb+srv://user:pass@cluster.mongodb.net/clinical_pipeline" \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300

# 4. Get your URL
gcloud run services describe $SERVICE --region $REGION --format="value(status.url)"
```

Then test it:

```bash
export API=https://your-cloud-run-url.run.app

curl $API/health

curl -X POST $API/documents/dailyprogressnotes \
  -H "Content-Type: application/json" \
  -d '{"residentName": "jon smith", "text": "patient was givn paracetamol 500mg"}'
```

---

## Environment Variables

| Variable    | Description                              | Default                        |
|-------------|------------------------------------------|--------------------------------|
| `MONGO_URI` | MongoDB connection string                | `mongodb://localhost:27017`    |
| `PORT`      | Server port (set automatically by Cloud Run) | `8080`                    |

---

## File Structure

```
.
├── server.py          ← FastAPI app entry point (start here)
├── pipeline.py        ← Pipeline orchestrator + /pipeline/* routes
├── review_api.py      ← Human review queue + /review/* routes
├── text_corrector.py  ← Chunking + LLM correction
├── ollama_client.py   ← Ollama HTTP client
├── name_memory.py     ← Persistent name dictionary
├── mongo.py           ← MongoDB connection + schemas
├── config.yaml        ← All configuration
├── Dockerfile         ← GCP Cloud Run image
├── docker-compose.yml ← Local dev stack (API + MongoDB)
└── requirements.txt   ← Python dependencies
```

---

## Interactive Docs

Once the server is running, visit:
- **Swagger UI:** http://localhost:8000/docs  
- **ReDoc:** http://localhost:8000/redoc
