from fastapi.testclient import TestClient
from src.simulation.call_generator import CallGenerator

def test_dashboard_api(tmp_path, monkeypatch):
    from src.api import main
    from src.processing.worker_pool import AuditWorkerPool
    from src.storage.database import AuditDatabase
    db = AuditDatabase(tmp_path / "api.db")
    monkeypatch.setattr(main, "db", db)
    monkeypatch.setattr(main, "pool", AuditWorkerPool(workers=1, database=db))
    client = TestClient(main.app)
    assert client.get("/").status_code == 200
    response = client.post("/api/demo", json={"scenario":"modified_amount","mode":"hybrid"})
    assert response.status_code == 200
    body = response.json()
    assert body["result"]["status"] == "FAIL"
    assert client.get("/api/summary").json()["total"] == 1
    assert client.get("/api/integrity").json()["valid"]
    event = next(e for e in body["call"]["events"] if e["event_type"] == "action_executed")
    replay = client.post("/api/replay", json={"call":body["call"],"event_id":event["event_id"]})
    assert replay.status_code == 200
    assert replay.json()["after"]["status"] == "PASS"
    assert client.get("/api/summary").json()["total"] == 1
    assert client.get("/api/benchmarks").status_code == 200
    assert client.post("/api/audit?mode=wrong", json=body["call"]).status_code == 422

def test_onnx_api_dispatch(tmp_path, monkeypatch):
    from src.api import main
    from src.processing.onnx_service import ONNXAuditService
    from src.storage.database import AuditDatabase
    from tests.test_onnx_service import FakePipeline
    db = AuditDatabase(tmp_path / "onnx.db")
    monkeypatch.setattr(main, "db", db)
    monkeypatch.setattr(main, "onnx_pool", ONNXAuditService(db, pipeline=FakePipeline(), identity="test"))
    client = TestClient(main.app)
    call = CallGenerator(seed=5).generate("modified_amount").model_dump(mode="json")
    response = client.post("/api/audit?mode=onnx", json=call)
    assert response.status_code == 200
    assert response.json()["mode"] == "onnx"
    assert response.json()["result"]["status"] == "FAIL"
    assert client.post("/api/audit?mode=onnx", json=call).json()["duplicate"]
    assert db.verify_integrity()["valid"]
