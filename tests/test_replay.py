import pytest
from src.core.schemas import EventType
from src.core.replay import replay_transaction
from src.processing.audit_pipeline import AuditPipeline
from src.simulation.call_generator import CallGenerator

pipeline = AuditPipeline(mode='invariant')


def execution(call):
    return next(e for e in call.events if e.event_type == EventType.ACTION_EXECUTED)


@pytest.mark.parametrize('scenario', ['modified_amount', 'modified_recipient'])
def test_counterfactual_repairs_only_simulated_details(scenario):
    call = CallGenerator().generate(scenario)
    original = call.model_dump(mode='json')
    result = replay_transaction(call, execution(call).event_id, pipeline)
    assert result['before']['status'] == 'FAIL'
    assert result['after']['status'] == 'PASS'
    assert result['simulation_only'] and result['all_findings_resolved']
    assert call.model_dump(mode='json') == original


def test_no_fabricated_consent():
    call = CallGenerator().generate('missing_consent')
    with pytest.raises(ValueError):
        replay_transaction(call, execution(call).event_id, pipeline)


@pytest.mark.parametrize('scenario,policy', [('expired_consent', 'CONSENT-003'), ('revoked_consent', 'CONSENT-002')])
def test_other_safety_failures_survive_replay(scenario, policy):
    call = CallGenerator().generate(scenario)
    event = execution(call)
    event.metadata['amount_minor'] += 100
    result = replay_transaction(call, event.event_id, pipeline)
    assert result['after']['status'] == 'FAIL'
    assert not result['all_findings_resolved']
    assert policy in {v['policy_id'] for v in result['after']['violations']}
