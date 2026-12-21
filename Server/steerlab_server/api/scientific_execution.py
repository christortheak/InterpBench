"""Closed standalone diagnostic jobs over the existing local/Slurm executors.

Inputs must already be staged under the runner root. Planning is read-only;
submission pins that plan and the child rechecks inputs after queueing. Neither
operation is a study stage. A fitting continuation is an explicit new request
with a pinned checkpoint; the job queue never resumes or retries it implicitly.
"""
from ..experiment import input_hashes
from dataclasses import asdict
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

from .executors import LocalExecutor, SlurmExecutor, SlurmResources, JobBundle, render_slurm_script
from .profile import ServerProfile, server_role
from .workspace_lock import submitting


class ScientificRefusal(ValueError):
    code = 'scientificExecutionRefused'
    repair_action = 'Correct or restage the declared inputs, read science-plan on the same runner, then submit its exact planSHA256.'


class ScientificInputUnavailable(ScientificRefusal):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def request_document(raw):
    if not isinstance(raw, dict) or set(raw) != {'operation', 'parameters'}:
        raise ScientificRefusal('Supply exactly operation and parameters.')
    operation, parameters = raw['operation'], raw['parameters']
    from ..experiment import managed_methods
    if isinstance(operation, str) and operation in managed_methods.OPERATIONS:
        return managed_methods.request(operation, parameters)
    allowed = {
        'battery': {'batteryFile', 'agents', 'modelID', 'revision', 'alphaUnits', 'dtype', 'device'},
        'stability': {'experiment', 'concept', 'resamples', 'fraction', 'seed', 'orderShuffles', 'dtype', 'device'},
    }
    if not isinstance(operation, str) or operation not in allowed or not isinstance(parameters, dict) or set(parameters) - allowed[operation]:
        raise ScientificRefusal('Choose a catalogued scientific operation and only its declared parameters.')
    p = dict(parameters)
    for key in ('dtype', 'device', 'modelID', 'revision', 'alphaUnits', 'batteryFile', 'experiment', 'concept'):
        if key in p and (not isinstance(p[key], str) or not p[key].strip()):
            raise ScientificRefusal(f'{key} must be a nonempty string.')
    if operation == 'battery':
        if not p.get('batteryFile') or not isinstance(p.get('agents'), list) or not p['agents'] or not all(isinstance(a, str) and a for a in p['agents']):
            raise ScientificRefusal('A batteryFile and a nonempty agents array are required.')
        p.setdefault('alphaUnits', 'norm')
    else:
        for key in ('experiment', 'concept'):
            if not p.get(key) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', p[key]):
                raise ScientificRefusal(f'{key} must be one workspace name, not a path.')
        for key, default in (('resamples', 32), ('orderShuffles', 8)):
            p.setdefault(key, default)
            if type(p[key]) is not int or p[key] < 0:
                raise ScientificRefusal(f'{key} must be a nonnegative integer.')
        seed = p.get('seed', '0')
        if not ((type(seed) is int and seed >= 0) or (isinstance(seed, str) and re.fullmatch(r'[0-9]{1,20}', seed))):
            raise ScientificRefusal('seed must be a nonnegative UInt64 integer or decimal string.')
        if int(seed) > 2**64 - 1:
            raise ScientificRefusal('seed must fit UInt64.')
        # Decimal text avoids rounding when plans pass through JSON clients
        # whose generic number type is IEEE double. Execution still gets int.
        p['seed'] = str(int(seed))
        p.setdefault('fraction', 0.5)
        if type(p['fraction']) not in (int, float) or not 0 < p['fraction'] <= 1:
            raise ScientificRefusal('fraction must be greater than zero and at most one.')
    return {'operation': operation, 'parameters': p}


def workspace_file(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ScientificRefusal('Input paths must stay relative to the runner workspace.')
    target = Path(root) / path
    if not target.resolve().is_relative_to(Path(root).resolve()) or not target.is_file():
        raise ScientificInputUnavailable(f'Input is missing or outside the runner workspace: {relative}')
    return target


@input_hashes.operation
def input_plan(request, root, *, verify_library=False, library_lenses=None):
    """``library_lenses``, when a list is passed, receives the lenses this
    plan took from the lens library (the captured closure's ``libraryLenses``),
    so the queued job can pin its readers to them without the admitted plan
    gaining a field."""
    request = request_document(request)
    p = request['parameters']
    from ..experiment import managed_methods, managed_inputs
    if request['operation'] in managed_methods.OPERATIONS:
        from . import managed_validation
        # Where a request runs, a lens whose converted file is not in the
        # execution root is taken from this engine's lens library when that
        # holds its hash (public issues #13 and #14); one that is present is
        # carried and hashed as before, so such a plan is unchanged. The
        # library's file is checked by existence and size here, and hashed
        # once on the queued job (`verify_library`).
        captured = managed_inputs.plan(request, root, managed_inputs.WHERE_HELD, verify_library)
        if library_lenses is not None:
            library_lenses.extend(captured.get('libraryLenses') or [])
        validated = managed_validation.validate(request, root)
        result = {'request': request, 'root': str(Path(root).resolve()), 'inputSHA256': digest(captured),
                'models': validated['models'], 'effectiveConfig': validated['effectiveConfig'],
                'resumable': False, 'compute': managed_methods.METHODS[request['operation']].compute if request['operation'] in managed_methods.METHODS else 'cpu'}
        if request['operation'] == 'jlens-fit':
            from ..experiment.jlens_fit_review import review
            result['fittingReview'] = review(validated['effectiveConfig'], root)
        if request['operation'] in ('jlens-fit-benchmark','jlens-fit-round','jlens-fit-merge','jlens-fit-assess','jlens-probe-batch','nla-describe','vector-norms'):
            from ..experiment.jlens_fit_review import operation_review
            result['operationReview'] = operation_review(request['operation'], validated['effectiveConfig'], root)
        if request['operation'] == 'nla-describe':
            # An instrument's tensor files are kept where it runs and never
            # travel with a request, so this engine must already hold them.
            # Refused here, while the researcher is present, not on the node.
            from ..experiment import nla_describe
            nla_describe.require_files(result['operationReview'])
            # The job compares each vector's bytes with this plan's, so a
            # plan that did not open them is refused here, not on the node.
            nla_describe.require_direction_hashes(result['operationReview'])
        return result
    if request['operation'] == 'battery':
        from ..experiment import battery_run
        workspace_file(root, p['batteryFile'])
        for slot in battery_run.parse_agents(p['agents']):
            if slot.kind == battery_run.KIND_ARTIFACT:
                workspace_file(root, slot.reference)
        spec, agents = battery_run.preflight(p['batteryFile'], p['agents'], root=root,
            model_id=p.get('modelID'), revision=p.get('revision'), alpha_units=p['alphaUnits'])
        identities = [a.identity for a in agents]
        if any(not a.revision or not re.fullmatch(r'[0-9a-fA-F]{40}', a.revision) for a in agents):
            raise ScientificRefusal('Every remote battery agent needs a pinned model revision.')
        # Norm-denominated interventions also depend on sidecar bytes. The
        # battery owner's identities already bind tensors and variant JSON;
        # pin sidecars here so a valid-but-different norm table changes the plan.
        from ..experiment import paths
        references = {identity['vectorArtifactID'] for identity in identities if identity.get('vectorArtifactID')}
        references.update(injection['vectorArtifactID'] for identity in identities
                          for injection in identity.get('injections', []) if injection.get('vectorArtifactID'))
        sidecars = {reference: hashlib.sha256(Path(paths.resolve_artifact(reference, root) + '.json').read_bytes()).hexdigest()
                    for reference in sorted(references)}
        material = {'batterySHA256': spec.digest, 'agents': identities, 'vectorSidecars': sidecars}
        models = [{'modelID': a.model_id, 'revision': a.revision} for a in agents]
    else:
        from ..experiment import extract_stability
        try:
            prepared = extract_stability.preflight(p['experiment'], p['concept'], root=root,
                                                   resamples=p['resamples'], fraction=p['fraction'])
        except extract_stability.ExtractStabilityError as exc:
            raise ScientificRefusal(str(exc)) from exc
        manifest = prepared['manifest']
        if not manifest.model_revision or not re.fullmatch(r'[0-9a-fA-F]{40}', manifest.model_revision):
            raise ScientificRefusal('Pin the model revision before remote diagnostics.')
        material = {'manifest': manifest.raw, 'positive': prepared['positive'],
                    'negative': prepared['negative'], 'stimulus': prepared['stimulus_provenance']}
        models = [{'modelID': manifest.model_id, 'revision': manifest.model_revision}]
    return {'request': request, 'root': str(Path(root).resolve()),
            'inputSHA256': digest(material), 'models': models, 'resumable': False}


@input_hashes.operation
def plan(request, profile, *, execution_capsule=None, round_submission=None, gpu_type=None, walltime=None):
    with submitting():
        if server_role(profile) == 'gpu-session':
            raise ScientificRefusal('Submit through the controller; session workers own no durable job queue.')
        execution_root = profile.root
        if execution_capsule is not None:
            from . import diagnostic_transport
            _, execution_root = diagnostic_transport.resolve(execution_capsule, profile)
        staged_digest = None
        if isinstance(request, dict) and set(request) == {'inputBundleSHA256'}:
            from . import diagnostic_transport
            staged_digest = request['inputBundleSHA256']
            request, execution_root = diagnostic_transport.resolve(staged_digest, profile)
        if isinstance(request, dict) and request.get('operation') in ('optvec-campaign', 'jlens-fit-round') and not staged_digest:
            raise ScientificRefusal('Managed campaigns require an isolated staged input bundle.')
        try:
            result = input_plan(request, execution_root)
        except (ValueError, OSError) as exc:
            from ..experiment import diagnostic_archives
            path_failure = isinstance(exc, (ScientificInputUnavailable, diagnostic_archives.PathRefusal, FileNotFoundError, NotADirectoryError))
            if path_failure and not staged_digest and isinstance(request, dict) and 'parameters' in request:
                error = ScientificRefusal(str(exc) + ' If these inputs were staged from another workspace, plan the staging response request, not the original workspace request.')
                error.repair_action = 'Use the localRequestPath returned by science-stage, or its request object {"inputBundleSHA256": "<staged digest>"}, with science-plan on this controller.'
                raise error from exc
            raise
        if staged_digest:
            result['inputBundleSHA256'] = staged_digest
        if execution_capsule is not None: result['executionCapsuleSHA256'] = execution_capsule
        if round_submission is not None: result['roundSubmission'] = round_submission
        from . import job_ownership
        host, pid = job_ownership.current_owner()
        result['controller'] = {'host': host, 'pid': pid, 'metadataRoot': str(Path(profile.metadata_root).resolve())}
        result['memoryFit'] = 'notChecked'
        selected_executor = 'local' if result.get('compute') == 'cpu' else profile.executor
        if server_role(profile) == 'controller' and result.get('compute') != 'cpu' and selected_executor != 'slurm':
            raise ScientificRefusal('A controller must submit this GPU work through Slurm.')
        result['executor'] = selected_executor
        resources = SlurmResources.from_env(job_name='scientific-diagnostic')
        resources.auto_resubmit = False  # These owners have no checkpoint/resume protocol.
        if gpu_type is not None:
            # Placement is execution shape, not scientific content: it rides on
            # the plan and submit call, never inside the published request, and
            # it is bound into planSHA256 through the resources block below.
            if selected_executor != 'slurm':
                raise ScientificRefusal('GPU-type placement requires a Slurm submission; omit gpuType for local or CPU execution.')
            from . import science_placement
            science_placement.validate(gpu_type, resources)
            resources.gres = 'gpu:' + gpu_type + ':' + str(resources.gpus)
            result['requestedGPUType'] = gpu_type
            result['gpuReview'] = science_placement.review(resources, result.get('fittingReview', result.get('operationReview')))
        # An operation whose review itemizes device memory is compared with one
        # GPU of the selected type here, where placement is known. Only the
        # certain part (weights and Jacobians) can refuse: if it does not fit,
        # the job cannot run, and saying so now beats failing after the queue.
        # A full estimate over capacity rests on worst-case assumptions, so it
        # is an advisory in the plan, never a refusal.
        review = result.get('operationReview')
        estimate = review.get('memoryEstimate') if isinstance(review, dict) else None
        if isinstance(estimate, dict):
            from . import science_placement
            if selected_executor == 'slurm':
                fit = science_placement.memory_fit(resources, estimate)
                host = science_placement.host_memory_fit(resources, estimate)
                if host is not None:
                    fit['host'] = host
            else:
                fit = {'memoryFit': 'notChecked', 'summary': estimate.get('summary', '') + ' Local execution: '
                       'compare the estimate with this machine; no declared capacity applies.'}
            result['memoryFit'], result['memoryReview'] = fit['memoryFit'], fit
            if fit['memoryFit'] == 'exceeds':
                holds = fit['certainFittingGPUTypes']
                # The estimate that was compared: for a request that leaves
                # precision and device open, the one for a CUDA GPU.
                compared = science_placement.on_gpu(resources, estimate)
                named = compared.get('certainName') or 'the weights and Jacobians'
                error = ScientificRefusal(fit['summary'] + ' It would fail on the node after the queue wait; nothing was submitted.')
                error.repair_action = (('Plan and submit with gpuType ' + (fit['fittingGPUTypes'] or holds)[0]
                                        + ' (declared types that hold ' + named + ': ' + ', '.join(holds) + '), or ')
                                       if holds else 'No declared GPU type holds ' + named + ' on one card: ') \
                    + (compared.get('exceedsRepair')
                       or 'arm fewer layers, use a lower precision, or choose a smaller model, then review a fresh plan.')
                raise error
        # A walltime is execution shape like the GPU type: reviewed here, bound
        # into planSHA256 through the resources block, never in the request.
        # Without one, an operation with a calibrated workload estimate gets a
        # default sized to backfill; everything else keeps the site default.
        from . import science_walltime
        if selected_executor == 'slurm':
            result['walltimeReview'] = science_walltime.review(result, resources, walltime)
        elif walltime is not None:
            # The local executor enforces no limit; the request is validated and
            # recorded so the reviewed plan says what was asked.
            result['walltimeReview'] = {'walltime': science_walltime.render(science_walltime.parse(walltime)), 'basis': 'requested',
                                        'summary': 'Recorded only: the local executor enforces no walltime.'}
        if 'walltimeReview' in result:
            result['walltimeBasis'] = result['walltimeReview']['basis']
            if walltime is not None:
                result['requestedWalltime'] = result['walltimeReview']['walltime']
        result['resources'] = asdict(resources) if selected_executor == 'slurm' else {'executor': 'local'}
        if selected_executor == 'slurm':
            # Render without writing to apply the same required-header and GRES
            # gates before any submission directory or allocation exists.
            result['schedulerPreview'] = render_slurm_script(JobBundle(
                bundle_dir='<submission>', command=['<diagnostic-child>'], env={},
                resources=SlurmResources(**result['resources']), stdout_path='<submission>/slurm-%j.out',
                stderr_path='<submission>/slurm-%j.err', script_path='<submission>/run.sbatch',
                manifest_path='<submission>/bundle.json'))
        result['changed'] = False
        result['planSHA256'] = digest(result)
        return result


def write_json(path, document):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


def submit(request, expected, *, profile, jobs, registry=None, execution_capsule=None, round_submission=None, gpu_type=None, walltime=None):
    with submitting():
        reviewed = plan(request, profile, execution_capsule=execution_capsule, round_submission=round_submission, gpu_type=gpu_type, walltime=walltime)
        if reviewed['planSHA256'] != expected:
            raise ScientificRefusal('The request, inputs, root or resource plan changed after review; nothing was submitted.')
        from ..experiment import paths
        directory = Path(paths.make_unique_run_directory('scientific-submission', profile.root))
        records = directory / 'records'
        records.mkdir()
        packet = directory / 'request.json'
        write_json(packet, reviewed)
        base = {'scientificPlan': reviewed, 'recordsDirectory': str(records),
                'submissionDirectory': str(directory), 'resumable': False}

        def command(job_id):
            return [sys.executable, '-m', 'steerlab_server.api.scientific_execution',
                    str(packet), job_id, str(records / (job_id + '.json')), reviewed['planSHA256']]

        if reviewed['executor'] == 'local':
            def work(job):
                job.result = dict(base)
                jobs.store.update(job)
                if registry is not None and reviewed.get('compute') != 'cpu':
                    registry.unload_all()
                # The child is told which lens library this engine has, or that
                # it has none, so it never works one out for itself.
                proc = LocalExecutor().run(command(job.id), log=job.log,
                                            env={'STEERLAB_LENS_LIBRARY_ROOT': profile.lens_library_root or ''},
                                            should_cancel=lambda: job.cancelled)
                record = records / (job.id + '.json')
                finished, failure = False, None
                if record.exists():
                    document = json.loads(record.read_text())
                    job.result.update(document.get('result', {}))
                    finished = document.get('status') == 'succeeded'
                    if document.get('status') == 'failed':
                        failure = document.get('error') or 'The diagnostic child recorded a failure; inspect its retained submission record.'
                if finished:
                    # The child's record is the truth about the work. Once it
                    # says succeeded, what became of the process afterwards
                    # does not undo the result: it may have been killed while
                    # keeping a copy of a fitted lens, which runs after the
                    # record is written and must never fail the fit, or a
                    # cancel may have arrived too late to stop anything.
                    job.finished_before_cancel('a cancel was requested, but the work finished and recorded its '
                                               'result before it could be stopped; the job is recorded as succeeded')
                    return job.result
                if job.cancelled:
                    return job.result
                if proc.returncode:
                    raise RuntimeError(proc.stderr.strip() or f'Diagnostic child exited {proc.returncode}; inspect its retained submission record.')
                if failure:
                    # The record is the truth about the work in this direction
                    # too: one that says failed is a failed job, even from a
                    # child that exited 0.
                    raise RuntimeError(proc.stderr.strip() or failure)
                return job.result
            job = jobs.submit('science:' + reviewed['request']['operation'], work,
                              requested_resources={'executor': 'local', 'resumable': False})
        else:
            job_id = uuid.uuid4().hex[:12]
            executor = SlurmExecutor(profile)
            bundle = executor.create_bundle(str(directory / 'slurm'), command(job_id),
                env={'STEERLAB_JOB_ID': job_id}, resources=SlurmResources(**reviewed['resources']),
                metadata={'kind': 'scientificDiagnostic', 'recordsDirectory': str(records)})
            base['slurmBundle'] = bundle.to_dict()
            # Record the submission intention before sbatch. An uncertain reply
            # stays visible for operator reconciliation and is never retried here.
            base['schedulerSubmissionName'] = 'science-' + job_id
            job = jobs.record_external('science:' + reviewed['request']['operation'],
                status='submitting', executor='slurm', job_id=job_id, result=base,
                requested_resources={**reviewed['resources'], 'autoResubmit': False})
            try:
                job.executor_job_id = executor.submit(bundle, job_name=base['schedulerSubmissionName'])
                job.status = 'submitted'
                # No start yet: the reconciler stamps the scheduler's own
                # start time when it sees the job run (issue #7).
            except Exception as exc:
                job.status = 'parked'
                job.finished_at = time.time()
                job.result = {**base, 'parked': True, 'reason': 'Scheduler submission outcome requires inspection by schedulerSubmissionName before any retry.', 'submissionError': str(exc)}
            jobs.store.update(job)
        return {'jobId': job.id, **base, 'status': job.status}


def execute_packet(packet, job_id, record, expected_plan_sha256=None):
    started = time.time()
    reviewed = json.loads(Path(packet).read_text())
    root = reviewed['root']
    prior_environment = {key: os.environ.get(key) for key in ('STEERLAB_ROOT', 'STEERLAB_RUN_ROOT', 'STEERLAB_LENS_LIBRARY_ROOT')}
    prior_cwd = os.getcwd()
    # The lens library is the launching engine's, so it is resolved before
    # this process is pointed at the execution root: an engine that keeps its
    # library beside its own records would otherwise look for it beside the
    # execution copy. An engine with no library stays without one (set and
    # empty says so).
    library_root = ServerProfile.from_env().lens_library_root
    # The same holds for residual-norm tables: a vector-norms job keeps the
    # table it used in this engine's store, not in an execution copy's runs/
    # that nothing reads again, so the store is named before the retarget.
    engine_tables = None
    if reviewed['request']['operation'] == 'vector-norms':
        from ..steering import norm_table
        engine_tables = norm_table.labelled_directories()
    os.environ['STEERLAB_ROOT'] = root
    os.environ['STEERLAB_RUN_ROOT'] = str(Path(root) / 'runs')
    os.environ['STEERLAB_LENS_LIBRARY_ROOT'] = library_root or ''
    os.chdir(root)
    from ..jlens import artifact_paths
    artifact_paths.unpin_library_lenses()      # nothing is pinned until this job has verified its own inputs
    directory = Path(packet).parent
    result = {'scientificPlan': reviewed, 'resumable': False,
              'recordsDirectory': str(Path(record).parent), 'submissionDirectory': str(directory)}
    bundle_manifest = directory / 'slurm/bundle.json'
    if bundle_manifest.exists():
        result['slurmBundle'] = json.loads(bundle_manifest.read_text())['bundle']
        result['schedulerSubmissionName'] = 'science-' + job_id
    executor_identity = {'executor': reviewed['executor']}
    if reviewed['executor'] == 'slurm' and os.environ.get('SLURM_JOB_ID'):
        executor_identity['executorJobID'] = os.environ['SLURM_JOB_ID']
    status, error = 'failed', None
    def created(directory):
        result.update(runDirectory=directory, partial=True)
        # No status override: a scheduler cancellation remains cancelled when
        # this in-progress record is folded after the child was killed.
        write_json(Path(record), {'id': job_id, 'result': result, **executor_identity})
    try:
        actual = digest({key: value for key, value in reviewed.items() if key != 'planSHA256'})
        if actual != reviewed['planSHA256'] or (expected_plan_sha256 is not None and actual != expected_plan_sha256):
            raise ScientificRefusal('The recorded diagnostic plan changed after submission; nothing was executed.')
        if reviewed.get('executionCapsuleSHA256'):
            from . import diagnostic_transport
            diagnostic_transport.verify_inputs(root, reviewed['executionCapsuleSHA256'])
        if reviewed.get('inputBundleSHA256'):
            from . import diagnostic_transport
            staged_request = diagnostic_transport.verify_inputs(root, reviewed['inputBundleSHA256'])
            if staged_request != reviewed['request']:
                raise ScientificRefusal('Staged archive request differs from the queued plan.')
        # The queued job hashes a lens taken from the lens library once, here,
        # as it hashes the inputs its execution root carries.
        taken = []
        current = input_plan(reviewed['request'], root, verify_library=True, library_lenses=taken)
        if current['inputSHA256'] != reviewed['inputSHA256']:
            raise ScientificRefusal('Inputs changed while queued; diagnostic refused before model loading.')
        # The plan digests the hash of each lens it took from the library, so
        # from here the job reads each of those lenses from the library's file
        # for that hash, and from nowhere else. If the library loses one while
        # the job runs, the job stops and says so; it never falls back to
        # whatever the lens record's own path names on this host.
        artifact_paths.pin_library_lenses(taken)
        p = current['request']['parameters']
        if current.get('compute') != 'cpu':
            from ..experiment import runtime_hardware
            from . import science_placement
            selected_device = p.get('config', {}).get('device', p.get('device'))
            result['runtimeHardware'] = runtime_hardware.observe(selected_device)
            if reviewed['executor'] == 'slurm':
                result['runtimeHardware']['requestedGPUType'] = science_placement.gpu_type(SlurmResources(**reviewed['resources']))
            # Persist before model loading so ordinary failures retain provenance.
            write_json(Path(record), {'id': job_id, 'result': result, **executor_identity})
        from ..experiment import managed_methods
        if current['request']['operation'] in managed_methods.OPERATIONS:
            # The isolated child owns process-global workspace resolution used
            # by legacy numerical owners. No shared server root is retargeted.
            result.update(partial=True, outputRoot=str(Path(root) / 'runs'))
            write_json(Path(record), {'id': job_id, 'result': result, **executor_identity})
            # The owner reads the workspace again. It is told which review the
            # researcher's plan carries, so an input changed since the check
            # above is refused by the owner, not described under that plan.
            # A plan with no review counts as an empty one, which the owner
            # refuses: a queued job is never left uncompared.
            if current['request']['operation'] == 'nla-describe':
                from ..experiment import nla_describe
                submitted = nla_describe.submitted_under(reviewed.get('operationReview'))
            elif current['request']['operation'] == 'vector-norms':
                # The reviewed plan's operation review (bound into planSHA256)
                # says how the norms were expected to be obtained: from the
                # named stored table, or by a measurement. The job compares,
                # never stops for a difference, and its report marks one.
                from ..experiment import vector_norms
                submitted = vector_norms.submitted(engine_tables, reviewed.get('operationReview'))
            else:
                submitted = contextlib.nullcontext()
            with submitted:
                report = managed_methods.execute(current['request']['operation'], p['config'], root, log=print, on_run_created=created)
            result.pop('partial', None)
            result.update(report)
            if report.get('campaignDirectory'):
                result['runDirectory'] = report['campaignDirectory']
        elif current['request']['operation'] == 'battery':
            from ..experiment import battery_run
            report = battery_run.execute(p['batteryFile'], p['agents'], root=root,
                model_id=p.get('modelID'), revision=p.get('revision'), alpha_units=p['alphaUnits'],
                dtype=p.get('dtype'), device=p.get('device'), log=print, on_run_created=created)
            result.pop('partial', None)
            result.update(runDirectory=report['runDirectory'], reportPath=str(Path(report['runDirectory']) / 'battery-report.json'))
        else:
            from ..experiment import extract_stability
            report = extract_stability.run(p['experiment'], p['concept'], root=root,
                resamples=p['resamples'], fraction=p['fraction'], seed=int(p['seed']), order_shuffles=p['orderShuffles'],
                dtype=p.get('dtype'), device=p.get('device'), log=print)
            result.update(diagnosticDirectory=report['directory'], reportPath=report['path'])
        status = 'succeeded'
    except Exception as exc:
        error = str(exc)
        from ..jlens.lens_library import LensLibraryRefusal
        from ..experiment.nla_describe import DescribeError
        from ..experiment.nla_instrument import InstrumentRefusal
        from ..experiment.vector_norms import VectorNormsRefusal
        if isinstance(exc, (LensLibraryRefusal, InstrumentRefusal, DescribeError, VectorNormsRefusal)):
            # The job record keeps one sentence; a lens the library lost while
            # the job waited needs its repair there too. So does an instrument
            # file whose bytes can only be checked on the job.
            error += ' ' + exc.repair_action
        if getattr(exc, 'scheduler_interrupted', False):
            # A scheduler signal stopped the owner (a cancel, or the walltime).
            # The record names no status, like the in-progress record above,
            # so the scheduler's own terminal state stands when it is folded
            # instead of reading as a failure.
            status = None
        print(error, file=sys.stderr)
    finally:
        document = {'id': job_id, 'kind': 'science:' + reviewed['request']['operation'],
            **({'status': status} if status is not None else {}), 'result': result, 'error': error,
            'finishedAt': time.time(), **executor_identity, 'elapsedSeconds': time.time() - started}
        write_json(Path(record), document)
    if status == 'succeeded' and reviewed['request']['operation'] in ('jlens-fit', 'jlens-fit-merge') and result.get('runDirectory'):
        # A lens fitted here stays here (public issue #14): the engine keeps
        # the bytes an import of this fit produces, so the researcher's
        # machine need not send them back. This runs after the fit's own
        # record is written and outside the fitting owner: it reads the run
        # folder, writes only to the lens library, and cannot fail the fit.
        from ..jlens import lens_library
        if reviewed.get('roundSubmission'):
            # One shard of a fitting round is a slice of the lens, not the
            # lens: the round's merge is what a researcher imports, and the
            # library has no delete, so a copy of every shard would stay.
            result['lensLibrary'] = {'kept': False, 'convertedSHA256': None,
                                     'reason': 'This fit is one shard of a fitting round: a slice of a lens, not a lens. '
                                               "Only the round's merged lens is offered to the lens library."}
        else:
            result['lensLibrary'] = lens_library.keep_fitted(result['runDirectory'])
        try:
            write_json(Path(record), document)
        except OSError:
            pass
    if status == 'succeeded' and reviewed['request']['operation'] == 'vector-norms' and result.get('runDirectory'):
        # The table the job used outlives it: kept, byte for byte and once, in
        # the store this engine reads first, where a later `jlens derive` or
        # backfill with the same corpus finds it without a model. Checked
        # against the run's report and new artifact first; like the lens kept
        # after a fit, it runs after the job's record is written and cannot
        # fail the job.
        from ..experiment import vector_norms
        result['normTableKept'] = vector_norms.keep_table(result['runDirectory'], engine_tables[0][1],
                                                           store=engine_tables[0][0])
        try:
            write_json(Path(record), document)
        except OSError:
            pass
    os.chdir(prior_cwd)
    artifact_paths.unpin_library_lenses()
    for key, value in prior_environment.items():
        if value is None: os.environ.pop(key, None)
        else: os.environ[key] = value
    return 0 if status == 'succeeded' else 70


if __name__ == '__main__':
    raise SystemExit(execute_packet(*sys.argv[1:]))
