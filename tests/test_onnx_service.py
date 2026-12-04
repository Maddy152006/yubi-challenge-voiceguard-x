from src.processing.onnx_service import ONNXAuditService
from src.processing.audit_pipeline import AuditPipeline
from src.simulation.call_generator import CallGenerator
from src.storage.database import AuditDatabase

class FakePipeline:
    def __init__(self):
        self.base = AuditPipeline(mode="invariant")

    def audit_batch(self, calls):
        return [self.base.audit(c) for c in calls]

def test_service_persists_and_deduplicates(tmp_path):
    db = AuditDatabase(tmp_path / "audit.db")
    service = ONNXAuditService(db, pipeline=FakePipeline(), identity="test")
    call = CallGenerator(seed=42).generate("modified_amount")
    first, second = list(service.process_stream([call, call]))
    assert first.result.status.value == "FAIL"
    assert first.persisted and not first.duplicate
    assert second.persisted and second.duplicate
    assert db.verify_integrity()["valid"]

def test_service_conflicting_payload(tmp_path):
    db = AuditDatabase(tmp_path / "audit.db")
    service = ONNXAuditService(db, pipeline=FakePipeline(), identity="test")
    call = CallGenerator(seed=42).generate("compliant")
    assert service.process_one(call).error is None
    changed = call.model_copy(deep=True)
    changed.agent_id += "-changed"
    assert "AuditConflictError" in service.process_one(changed).error

def test_service_isolates_failed_call():
    class Failing(FakePipeline):
        def audit_batch(self, calls):
            if any(c.agent_id == "bad" for c in calls):
                raise ValueError("input rejected")
            return super().audit_batch(calls)
    service = ONNXAuditService(pipeline=Failing(), identity="test")
    gen = CallGenerator(seed=42)
    good = gen.generate("compliant")
    bad = gen.generate("compliant")
    bad.agent_id = "bad"
    first, second = list(service.process_stream([good, bad]))
    assert first.result.call_id == good.call_id
    assert second.result is None and second.error

def test_service_rejects_result_mismatch():
    class Wrong(FakePipeline):
        def audit_batch(self, calls):
            return [r.model_copy(update={"call_id":"wrong"}) for r in super().audit_batch(calls)]
    service = ONNXAuditService(pipeline=Wrong(), identity="test")
    outcome = service.process_one(CallGenerator().generate("compliant"))
    assert outcome.result is None and "association" in outcome.error
