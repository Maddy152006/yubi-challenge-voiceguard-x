from pathlib import Path
from uuid import uuid4
import json
from dataclasses import asdict
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.core.schemas import CallRecord, EventType, Speaker
from src.processing.worker_pool import AuditWorkerPool
from src.storage.database import AuditDatabase
from src.simulation.call_generator import CallGenerator
from src.simulation.adversarial_generator import AdversarialGenerator

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title='VoiceGuard X', version='2.0.0')
db = AuditDatabase(ROOT / 'data/voiceguard.db')
pool = AuditWorkerPool(workers=1, database=db)

class Demo(BaseModel):
    scenario: str = 'compliant'
    attack: str = 'none'
    text: str = Field(default='', max_length=10000)

@app.get('/api/summary')
def summary():
    return db.summary()

@app.get('/api/recent')
def recent():
    return db.recent(30)

@app.get('/api/integrity')
def integrity():
    return db.verify_integrity()

@app.get('/api/benchmarks')
def benchmarks():
    reports = {}
    for name in ['detector_comparison_v1','detector_comparison_v2','stress_100k_v1','stress_100k_v2','storage_performance_v1','detector_holdout_v2']:
        path = ROOT / 'results' / (name + '.json')
        if path.exists():
            reports[name] = json.loads(path.read_text(encoding='utf-8-sig'))
    return reports

def audit(call):
    outcome = pool.process_one(call)
    if outcome.error:
        raise HTTPException(409 if 'AuditConflictError' in outcome.error else 500, 'Audit could not be completed')
    return {'result': outcome.result.model_dump(mode='json'), 'duplicate': outcome.duplicate}

@app.post('/api/audit')
def audit_external(call: CallRecord):
    return audit(call)

@app.post('/api/demo')
def demo(request: Demo):
    try:
        call = CallGenerator(seed=42).generate(request.scenario)
        if request.text.strip():
            event = next(e for e in reversed(call.events) if e.speaker == Speaker.AGENT and e.event_type == EventType.MESSAGE)
            event.text = request.text
        if request.attack != 'none':
            call = AdversarialGenerator(seed=42).mutate_call(call, request.attack)
        call.call_id = 'demo-' + uuid4().hex
    except (ValueError, StopIteration) as e:
        raise HTTPException(400, str(e)) from e
    return {**audit(call), 'call': call.model_dump(mode='json')}

@app.get('/api/scenarios')
def scenarios():
    return list(CallGenerator.SCENARIOS)

app.mount('/', StaticFiles(directory=ROOT / 'dashboard', html=True), name='dashboard')
