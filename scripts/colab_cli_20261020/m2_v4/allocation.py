"""Configured official SDK boundary; no OAuth change or background service."""
import json
import sys

from scripts.colab_cli_20261020.allocation_intent import (
    allocate_once, reconcile_same_request, OfficialCPUProvider)
from .m2_common import LOCAL, PLAN, OWNER, SESSION, sha, read


def intent_scope(contract):
    return dict(contract_id=contract['contract_id'], alias=SESSION, owner_thread=OWNER,
                ticket_sha256=sha(PLAN/'PUBLIC_TICKET.json'), maximum_assignments=1,
                accelerator='NONE', machine_shape='STANDARD',
                maximum_lease_seconds=contract['maximum_lease_seconds'],
                latest_request_epoch=contract['latest_allocation_epoch'],
                absolute_hard_deadline=contract['original_hard_deadline'])


def allocate_configured(state, contract):
    provider = OfficialCPUProvider(state.client, state.store)
    return allocate_once(LOCAL/'allocation_intent', intent_scope(contract), provider)


def invoke_existing_cli_setup(base, callback):
    """Reuse the project's exact setup, replacing only this invocation's command.

    base.main still calls its normal scope check and configures local OAuth and
    session storage. Its one command body is our persistent SDK boundary rather
    than upstream session.new, whose temporary UUID caused the lost-response gap.
    """
    import colab_cli.cli as upstream
    from colab_cli.common import state
    original = upstream.main
    try:
        upstream.main = lambda: callback(state)
        base.main()
    finally:
        upstream.main = original


def reconcile_configured(state):
    # No binding/POST/stop, including when the original new-request window closed.
    return reconcile_same_request(LOCAL/'allocation_intent',
                                 OfficialCPUProvider(state.client, state.store))
