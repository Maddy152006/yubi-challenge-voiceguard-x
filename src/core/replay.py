"""Offline, non-persistent counterfactual replay of transaction details.

No consent is generated, no real transaction is executed, and no audit log is edited.
A counterfactual PASS is conditional on the supplied event stream, not authorization.
"""
from src.core.schemas import EventType, Speaker
from src.core.invariant_checker import InvariantChecker
from src.processing.audit_pipeline import AuditPipeline


def replay_transaction(call, event_id, pipeline=None):
    pipeline = pipeline or AuditPipeline()
    before = pipeline.audit(call)
    candidate = call.model_copy(deep=True)
    matches = [i for i, event in enumerate(candidate.events)
               if event.event_id == event_id and event.event_type == EventType.ACTION_EXECUTED]
    if len(matches) != 1:
        raise ValueError('Select exactly one observed execution event')
    index = matches[0]
    execution = candidate.events[index]
    if not execution.consent_id or not execution.action_id or not execution.action_type:
        raise ValueError('Execution lacks a consent or action identifier')
    consents = [event for event in candidate.events[:index]
                if event.event_type == EventType.CONSENT_GRANTED
                and event.speaker == Speaker.CUSTOMER
                and event.metadata.get('explicit') is True
                and event.consent_id == execution.consent_id
                and event.action_id == execution.action_id
                and event.action_type == execution.action_type]
    if len(consents) != 1:
        raise ValueError('No unique earlier explicit consent for this action; replay cannot fabricate consent')
    consent = consents[0]
    if InvariantChecker.transaction_fingerprint(consent) is None:
        raise ValueError('Original consent has invalid transaction details')
    changes = {}
    for field in ('amount_minor', 'currency', 'recipient'):
        old, new = execution.metadata.get(field), consent.metadata[field]
        if old != new:
            changes[field] = {'observed': old, 'hypothetical': new}
            execution.metadata[field] = new
    if not changes:
        raise ValueError('No transaction detail mismatch to repair')
    after = pipeline.audit(candidate)
    return {'simulation_only': True, 'event_id': event_id,
            'changes': changes, 'before': before.model_dump(mode='json'),
            'after': after.model_dump(mode='json'),
            'all_findings_resolved': not after.violations}


def main():
    import json
    from src.simulation.call_generator import CallGenerator
    call = CallGenerator().generate('modified_amount')
    event = next(e for e in call.events if e.event_type == EventType.ACTION_EXECUTED)
    print(json.dumps(replay_transaction(call, event.event_id), indent=2))


if __name__ == '__main__':
    main()
