"""Execution placement from the controller's declarations, never scientific identity."""
from .executors import SlurmResources


def gpu_type(resources):
    gres = resources.gres or ''
    return gres.split(':')[1] if gres.startswith('gpu:') else (gres or None)


def validate(value, resources):
    if not isinstance(value, str) or value not in resources.gpu_types:
        from .scientific_execution import ScientificRefusal
        error = ScientificRefusal('GPU type ' + repr(value) + ' is not declared for this site: '
                                  + (', '.join(resources.gpu_types) or 'no GPU vocabulary declared') + '.')
        error.repair_action = 'Choose one of the declared GPU types, or omit gpuType for the site default.'
        raise error
    return value


def capabilities(profile):
    from .profile import server_role
    resources = SlurmResources.from_env()
    return {'available': profile.executor == 'slurm' and server_role(profile) != 'gpu-session',
            'gpuTypes': resources.gpu_types, 'defaultGPUType': gpu_type(resources),
            'gpuVRAMGB': resources.gpu_vram_gb}


def on_gpu(resources, estimate):
    """The estimate that applies to a job placed on one of the site's GPUs.

    An operation whose request leaves both the precision and the device to
    the engine cannot say what its weights weigh until it knows the device,
    so its estimate has no certain part, and carries ``onCUDA``: the same
    estimate for a CUDA GPU. A job this controller places on a GPU type runs
    on that GPU, so that is the one to compare. With no GPU type, or no such
    part, the estimate is returned as it is.

    One thing this cannot see: a job's own environment can name another
    device (``STEERLAB_DEVICE``), which the loader obeys. A site that sends
    GPU jobs to something other than CUDA would be compared at the wrong
    precision here, and would find out at the load.
    """
    estimate = estimate if isinstance(estimate, dict) else {}
    assumed = estimate.get('onCUDA')
    if (resources is None or not gpu_type(resources) or not isinstance(assumed, dict)
            or type(estimate.get('certainBytes')) is int):
        return estimate
    merged = {**estimate, **assumed}
    if type(merged.get('weightBytes')) is int:
        # Said only of an estimate that counted something at that precision:
        # Jacobians alone are float32 whatever the run precision is.
        merged['precisionBasis'] = ('counted at bfloat16, which the engine chooses on a CUDA GPU when a request '
                                    'leaves the precision open')
    return merged


def memory_fit(resources, estimate):
    """``_memory_fit``, saying what the estimate left out of its certain part.

    An estimate that could not count something it would otherwise hold to a
    GPU says so in ``uncounted`` (a checkpoint whose stored precision is not
    known, so its weights have no size in memory). That is never a refusal
    and never silence: the sentence is in the summary whatever the outcome
    (a refusal on the known part says it too, so a repair that names a
    larger GPU is not read as "the model fits there"), and where the known
    part does not refuse it is the plan's advisory.
    """
    fit = _memory_fit(resources, estimate)
    uncounted = on_gpu(resources, estimate).get('uncounted')
    if uncounted and type(fit.get('certainBytes')) is int:
        fit['summary'] = fit['summary'] + ' ' + uncounted
        fit['uncounted'] = uncounted
        if fit['memoryFit'] != 'exceeds':
            fit['advisory'] = ((fit['advisory'] + ' ') if fit.get('advisory') else '') + uncounted \
                + ' Compare the model with the selected GPU yourself before you submit.'
    return fit


def _memory_fit(resources, estimate):
    """Compare an operation's reviewed device-memory estimate with one GPU of the selected type.

    The estimate carries a certain part (``certainBytes``: what is resident
    whatever the inputs are) and, when it can be computed, a fuller
    ``totalBytes`` that adds assumed activations and headroom. Both compare
    against the site's declared VRAM for the type (a model loads onto one
    GPU, so it is one card's capacity):

    * ``exceeds`` — the certain part alone does not fit. A concrete problem:
      the caller refuses.
    * ``mayNotFit`` — the certain part fits but the full estimate does not.
      An advisory with the levers; nothing is refused.
    * ``fits`` — the full estimate fits; ``certainPartFits`` — only the
      certain part could be estimated, and it fits.
    * ``capacityUnknown`` / ``notChecked`` — no declared VRAM, or no estimate.
    """
    estimate = on_gpu(resources, estimate)
    certain, total = estimate.get('certainBytes'), estimate.get('totalBytes')
    if type(certain) is not int:
        return {'memoryFit': 'notChecked', 'summary': estimate.get('summary', 'No memory estimate is available.')}
    full = total if type(total) is int else None
    declared = dict(getattr(resources, 'gpu_vram_gb', None) or {}) if resources is not None else {}
    selected = gpu_type(resources) if resources is not None else None
    vram = declared.get(selected)

    def holding(size):
        return sorted((name for name, gb in declared.items() if gb * 1024**3 >= size),
                      key=lambda name: (declared[name], name))

    fitting = holding(full if full is not None else certain)
    result = {'certainBytes': certain, 'estimatedBytes': full, 'gpuType': selected, 'declaredVRAMGB': vram,
              'fittingGPUTypes': fitting, 'certainFittingGPUTypes': holding(certain),
              'tokenBasis': estimate.get('tokenBasis', 'exact')}
    # An operation without Jacobians names its own certain part.
    named = estimate.get('certainName') or 'the weights and Jacobians'
    certain_text = f'{certain / 1024**3:.1f} GiB for {named}'
    full_text = f'about {full / 1024**3:.1f} GiB in all' if full is not None else 'activations not estimated'
    needed = f'{certain_text} ({full_text})'
    if estimate.get('precisionBasis'):
        needed += ', ' + estimate['precisionBasis'] + ','
        result['precisionBasis'] = estimate['precisionBasis']
    if vram is None:
        where = f'no VRAM is declared for {selected}' if selected else 'no GPU type is selected'
        advice = (' Declared types that hold it: ' + ', '.join(fitting) + '.') if fitting else ''
        return {**result, 'memoryFit': 'capacityUnknown',
                'summary': f'The job needs {needed} on one GPU, but {where}, so it is not compared.' + advice}
    capacity = f'one {selected} declares {vram} GB'
    if certain > vram * 1024**3:
        return {**result, 'memoryFit': 'exceeds',
                'summary': f'The job needs {needed} on one GPU; {capacity}, less than {named} alone.'}
    if full is not None and full > vram * 1024**3:
        levers = (('choose gpuType ' + ' or '.join(fitting) + ' at plan and submit, ') if fitting else '') \
            + 'set maxTokens to shorten the longest prompt, or arm fewer layers'
        return {**result, 'memoryFit': 'mayNotFit',
                'summary': f'The job needs {needed} on one GPU; {capacity}. {named[0].upper() + named[1:]} fit; the '
                           'rest of the estimate is a worst case (eager attention, activations for the longest '
                           'prompt, headroom), so the job may run, or may run out of memory on the node.',
                'advisory': 'The full memory estimate exceeds the selected GPU. To be safe, ' + levers + '.'}
    if full is None:
        return {**result, 'memoryFit': 'certainPartFits',
                'summary': f'The job needs {needed} on one GPU; {capacity}. Activations are not estimated here.'}
    return {**result, 'memoryFit': 'fits', 'summary': f'The job needs {needed} on one GPU; {capacity}.'}


def slurm_memory_bytes(value):
    """Bytes for a Slurm ``--mem`` value (a number with an optional K, M, G, or T
    suffix, megabytes when bare), or None when there is none or it cannot be read."""
    import re
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([KMGT]?)B?\s*', str(value or ''), re.IGNORECASE)
    if not match:
        return None
    scale = {'': 1024**2, 'K': 1024, 'M': 1024**2, 'G': 1024**3, 'T': 1024**4}[match[2].upper()]
    return int(float(match[1]) * scale)


def host_memory_fit(resources, estimate):
    """Compare the host memory an operation's review itemizes with the job's Slurm memory request.

    Advisory only: the request is the site's declaration and the rest of the
    process (the model load among it) also uses host memory, so ``exceeds``
    (the itemized part alone is more than the request) and ``mayExceed``
    (more than half of it) inform the plan and never refuse it.

    Two things are itemized, each under its own name and with its own
    levers: a capture a job holds on the host (``hostCaptureBytes``), and the
    files a job reads whole into host memory before it places them on the
    device (``hostBytesAtPeak``, an instrument's adapters). Advice to shorten
    a prompt or arm fewer layers belongs to the first and is never given for
    the second.
    """
    estimate = on_gpu(resources, estimate)
    capture, files = estimate.get('hostCaptureBytes'), estimate.get('hostBytesAtPeak')
    if type(capture) is int:
        key, itemized, what = 'hostCaptureBytes', capture, 'capture'
        held = f'The capture holds about {capture / 1024**3:.1f} GiB on the host'
        levers = ('set maxTokens to shorten the longest prompt, arm fewer layers, or raise the site\'s Slurm memory '
                  'request (STEERLAB_SLURM_MEMORY)')
    elif type(files) is int:
        key, itemized, what = 'hostBytesAtPeak', files, 'files'
        held = (f'The job reads its adapter files whole and holds about {files / 1024**3:.1f} GiB of them on the '
                'host at its peak')
        levers = 'raise the site\'s Slurm memory request (STEERLAB_SLURM_MEMORY)'
    else:
        return None
    requested = slurm_memory_bytes(getattr(resources, 'memory', None))
    result = {key: itemized, 'itemized': key, 'requestedMemory': getattr(resources, 'memory', None),
              'requestedBytes': requested}
    if requested is None:
        return {**result, 'hostFit': 'notChecked',
                'summary': held + '; the job declares no memory request this review can read, so the site default applies.'}
    if requested == 0:
        # Slurm reads --mem=0 as all of the node's memory, which this review cannot size.
        return {**result, 'hostFit': 'notChecked',
                'summary': held + "; the job requests all of the node's memory (--mem=0), so it is not compared."}
    asked = f'the job requests {getattr(resources, "memory")} ({requested / 1024**3:.1f} GiB)'
    alone = 'The capture alone exceeds' if what == 'capture' else 'These files alone exceed'
    if itemized > requested:
        return {**result, 'hostFit': 'exceeds', 'summary': held + ', more than ' + asked + '.',
                'advisory': alone + ' the memory request, so the job may be killed for memory. '
                            'To be safe, ' + levers + '.'}
    if itemized > requested / 2:
        return {**result, 'hostFit': 'mayExceed', 'summary': held + ', more than half of what ' + asked + '.',
                'advisory': 'With the rest of the process, the job may exceed its memory request. To be safe, '
                            + levers + '.'}
    return {**result, 'hostFit': 'fits', 'summary': held + '; ' + asked + '.'}


def review(resources, operation_review):
    selected = gpu_type(resources)
    result = {'gpuType': selected, 'declaredVRAMGB': resources.gpu_vram_gb.get(selected),
              'memoryFit': 'notChecked',
              'summary': 'GPU capacity is the site declaration, not a peak-memory estimate or a verified workload fit.'}
    estimate = on_gpu(resources, (operation_review or {}).get('memoryEstimate'))
    if type(estimate.get('certainBytes')) is int:
        fit = memory_fit(resources, estimate)
        result.update(memoryFit=fit['memoryFit'], memorySummary=fit['summary'])
    pilot = (operation_review or {}).get('pilotMeasurement')
    if pilot:
        result['pilotHardware'] = pilot.get('hardware')
        result['throughputScope'] = ('The throughput estimate was measured on the recorded pilot hardware. '
                                    'Do not treat it as a measurement on the selected GPU; different hardware requires a new benchmark.')
    return result
