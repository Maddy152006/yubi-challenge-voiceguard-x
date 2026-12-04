from pathlib import Path
from uuid import uuid4
import json
import os
from typing import Literal
from src.processing.onnx_service import ONNXAuditService
from src.core.replay import replay_transaction
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.core.schemas import CallRecord, EventType, Speaker
from src.processing.worker_pool import AuditWorkerPool
from src.storage.database import AuditDatabase
from src.simulation.call_generator import CallGenerator
from src.simulation.adversarial_generator import AdversarialGenerator

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title='VoiceGuard X', version='3.8.0')
db = AuditDatabase(os.getenv('VG_DATABASE', str(ROOT / 'data/voiceguard.db')))
pool = AuditWorkerPool(workers=1, database=db)
onnx_pool = ONNXAuditService(database=db)
Mode = Literal["hybrid", "onnx"]

class Demo(BaseModel):
    mode: Mode = 'hybrid'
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
    for name in ['detector_comparison_v1','detector_comparison_v2','stress_100k_v1','stress_100k_v2','storage_performance_v1','holdout_v2','onnx_optimization_recovered','batch_optimization','final_v3_benchmark_20261204_203832_120364','v3_safety_validation']:
        path = ROOT / 'tests' / 'results' / (name + '.json')
        if path.exists():
            reports[name] = json.loads(path.read_text(encoding='utf-8-sig'))
    return reports

def audit(call, mode="hybrid"):
    outcome = (onnx_pool if mode == "onnx" else pool).process_one(call)
    if outcome.error:
        raise HTTPException(409 if 'AuditConflictError' in outcome.error else 500, 'Audit could not be completed; check model setup, input limits or call ID conflict.')
    return {'result': outcome.result.model_dump(mode='json'), 'duplicate': outcome.duplicate, 'mode': mode}

@app.post('/api/audit')
def audit_external(call: CallRecord, mode: Mode = "hybrid"):
    return audit(call, mode)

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
    return {**audit(call, request.mode), 'call': call.model_dump(mode='json')}

@app.get('/api/scenarios')
def scenarios():
    return list(CallGenerator.SCENARIOS)

class ReplayRequest(BaseModel):
    call: CallRecord
    event_id: str

@app.post('/api/replay')
def replay(request: ReplayRequest):
    try:
        return replay_transaction(request.call, request.event_id)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

app.mount('/', StaticFiles(directory=ROOT / 'src' / 'dashboard', html=True), name='dashboard')
