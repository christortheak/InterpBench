"""Closed execution-copy, evidence and cleanup adapters."""
from fastapi import APIRouter, HTTPException
from . import diagnostic_transport as transport, diagnostic_cleanup as cleanup
from .profile import ServerProfile
from .workspace_lock import submitting
from ..experiment import diagnostic_archives as archives


def build_router(state):
    router = APIRouter()
    def fields(body, wanted):
        if not isinstance(body, dict) or set(body) != set(wanted):
            raise archives.Refusal('Supply exactly ' + ', '.join(wanted))
    def perform(callback):
        try:
            if state.jobs is None: raise archives.Refusal('Use the controller that owns durable job records.')
            return callback()
        except (ValueError, OSError, KeyError, TypeError) as exc:
            # A request that refers to a lens this engine does not hold keeps
            # its own code (`lensNotInLibrary`, `lensLibraryUnavailable`), so a
            # client can tell it from a damaged archive. Every other refusal
            # here keeps the family's code.
            from ..jlens.lens_library import LensLibraryRefusal
            code = exc.code if isinstance(exc, LensLibraryRefusal) else 'diagnosticTransportRefused'
            raise HTTPException(409, detail={'code': code, 'reason': str(exc), 'repairAction': getattr(exc, 'repair_action', archives.Refusal.repair_action)}) from exc
    @router.post('/api/science/workspace/{action}')
    def workspace(action: str, body: dict):
        from pathlib import Path
        from ..client.diagnostic_commands import workspace_action, reason_for, repair_for, roster_errors

        def refusal(exc):
            # This route runs the local actions both command lines run, so it
            # says what they say: the sentence and the repair are chosen where
            # theirs are (`reason_for`, `repair_for`), by the action that was
            # asked. The status is 409 for every refusal, and the code is the
            # exception's own, as before. No other route here does this: the
            # routes below are the engine's, and send what they sent.
            return HTTPException(409, detail={'code': getattr(exc, 'code', 'diagnosticTransportRefused'), 'reason': reason_for(exc), 'repairAction': repair_for(exc, action)})
        try:
            with submitting():
                root = ServerProfile.from_env().root
                if not isinstance(body.get('workspaceRoot'), str) or Path(body['workspaceRoot']).resolve() != Path(root).resolve():
                    other = archives.Refusal('This workbench is serving another workspace.')
                    other.repair_action = ('Give workspaceRoot as the workspace folder this engine serves, or send '
                                           'the request to the engine that serves that workspace.')
                    raise other
                if action in ('artifact-plan', 'artifact-import'):
                    from .artifact_import_routes import description_path
                    description_path(body.get('descriptionFile'), root)
                return workspace_action(action, body)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise refusal(exc) from exc
        except Exception as exc:
            # A roster or a qualification record that does not validate. The
            # two readers raise classes of their own, which are none of the
            # above, so this route answered 500 for a document a person can
            # correct. Only the SAE actions read one; anything else is raised
            # as it was.
            if not (action.startswith('sae-') and isinstance(exc, roster_errors())):
                raise
            raise refusal(exc) from exc

    @router.post('/api/science/stage')
    def stage(body: dict):
        def work():
            fields(body, ['bundlePath', 'bundleSHA256'])
            with submitting(): return transport.stage(body['bundlePath'], body['bundleSHA256'], ServerProfile.from_env())
        return perform(work)
    @router.post('/api/science/jobs/{job_id}/export')
    async def export(job_id: str):
        # An export tars and hashes a job's whole output (12 GB in the
        # 2026-09-13 incident). It runs on the ONE-worker export executor —
        # exports serialize, and none of them occupies a request-threadpool
        # token — so the rest of the API keeps answering while it works.
        # Refusal mapping and success body are `perform`'s, unchanged.
        def work():
            with submitting(): return transport.export(job_id, state.jobs, ServerProfile.from_env())
        from .transfer_limits import limits_for
        try:
            if state.jobs is None: raise archives.Refusal('Use the controller that owns durable job records.')
            return await limits_for(state).run_export(work)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HTTPException(409, detail={'code': 'diagnosticTransportRefused', 'reason': str(exc), 'repairAction': getattr(exc, 'repair_action', archives.Refusal.repair_action)}) from exc
    @router.post('/api/science/jobs/{job_id}/cleanup-plan')
    def plan(job_id: str, body: dict):
        def work():
            fields(body, ['custody'])
            return cleanup.plan(job_id, body['custody'], state.jobs, ServerProfile.from_env())
        return perform(work)
    @router.post('/api/science/jobs/{job_id}/cleanup-apply')
    def apply(job_id: str, body: dict):
        def work():
            fields(body, ['custody', 'planSHA256', 'confirmRemoval'])
            return cleanup.apply(job_id, body['custody'], body['planSHA256'], state.jobs, ServerProfile.from_env(), confirmed=body['confirmRemoval'])
        return perform(work)
    @router.post('/api/science/campaign/{job_id}/{action}')
    def campaign(job_id: str, action: str, body: dict):
        from . import managed_campaign
        def work():
            fields(body, [] if action in ('status', 'plan') else ['planSHA256', 'confirmAction'])
            return managed_campaign.action(job_id, action, body.get('planSHA256'), body.get('confirmAction'), state.jobs, ServerProfile.from_env())
        return perform(work)
    @router.post('/api/science/fitting-round/{job_id}/{action}')
    def fitting_round(job_id: str, action: str, body: dict):
        from . import jlens_rounds
        def work():
            placement_keys = {'gpuType', 'shardGPUTypes', 'walltime', 'shardWalltimes'} if action in ('plan', 'submit', 'cancel') else set()
            fields({k: v for k, v in body.items() if k not in placement_keys}, [] if action in ('status', 'plan', 'merge-plan') else ['planSHA256', 'confirmAction'])
            return jlens_rounds.action(job_id, action, body.get('planSHA256'), body.get('confirmAction'), state.jobs, ServerProfile.from_env(),
                                      gpu_type=body.get('gpuType'), shard_gpu_types=body.get('shardGPUTypes'),
                                      walltime=body.get('walltime'), shard_walltimes=body.get('shardWalltimes'))
        return perform(work)
    return router
