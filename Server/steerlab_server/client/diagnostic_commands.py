"""Local custody owners and remote transport adapters for the portable client."""
import json
import os
import re
from pathlib import Path
from ..cli_envelope import CLIResult
from ..experiment import diagnostic_archives as archives, paths, science_catalog
from . import science_files


def validate(invocation, count):
    """An incomplete command line is refused by name: the positional it
    lacks, each required flag it lacks, and each flag given twice. Swift twin:
    ``DiagnosticArguments.init``."""
    spec = invocation.spec
    missing = [flag for flag in spec.required_flags if flag not in invocation.flags]
    repeated = [flag for flag, values in invocation.flags.items() if len(values) != 1]
    if len(invocation.positionals) != count or missing or repeated:
        raise science_files.usage(spec.label, (spec.positional or '<argument>') if count else '',
                                  len(invocation.positionals), missing, repeated,
                                  verb=spec.verb if spec.family == 'science' else None)


def refusal_fields(exc):
    """How a declined local workspace action is reported, on BOTH clients: the
    Python client's ``science`` verbs below, and the Mac command line and app
    through the bridge (``diagnostic_workspace``), which carries these fields
    to the Mac. The one place the classification is made.

    A request in the wrong shape — :class:`~..experiment.diagnostic_archives.MalformedRequest`,
    or an unknown method or operation name — is ``blocked`` (64): nothing
    ran, and the repair is to retype it. A file named for the verb to read
    that is not there, or cannot be read, is ``notFound`` (66), with its own
    code. Anything else an action declines is ``refused`` (65): the request
    was well formed, and what it names (a run folder with no report, an
    archive that fails custody, a changed plan) needs repairing first."""
    if isinstance(exc, science_files.FileRefusal):
        return {'code': exc.code, 'state': science_files.STATE}
    malformed = isinstance(exc, (archives.MalformedRequest, science_catalog.ScienceRefusal))
    code = (getattr(exc, 'code', None) or getattr(exc, 'gate', None)
            or ('usage' if malformed else archives.Refusal.code))
    return {'code': code, 'state': 'blocked' if malformed else 'refused'}


#: The verbs that are about the custody of an archive or of evidence:
#: importing it, verifying it, and listing it here, and, through a runner,
#: staging, exporting, fetching, and cleaning up. A refusal there that names no
#: repair of its own keeps the archive family's sentence
#: (``archives.Refusal.repair_action``), which is about exactly that. Every
#: other verb's refusal gets a repair about what that verb was asked.
CUSTODY_ACTIONS = frozenset({'import', 'verify-custody', 'custody',
                             'science-stage', 'science-export', 'science-fetch', 'cleanup-plan', 'cleanup-apply'})

#: A missing or nonordinary input (``archives.PathRefusal``) outside the
#: custody verbs: the reason names the path, and it is a path in the workspace.
INPUT_PATH_REPAIR = ('Put the file or folder the reason names in the workspace as an ordinary file or folder, not '
                     'a symbolic link, or correct the path that names it. Then run the command again. A path '
                     'inside a request, an answers file, or a roster is read from the workspace folder.')

#: A request this client's planner cannot read
#: (``scientific_execution.ScientificRefusal``, raised here by the request's
#: own reader). That class's repair is about a staged request on a runner, and
#: planning and packaging happen before anything is staged.
REQUEST_SHAPE_CODE = 'scientificExecutionRefused'
REQUEST_SHAPE_REPAIR = ('Correct the request file, or publish it again with `science draft` and `science publish`: '
                        '`science operation <operation>` shows the parameters an operation takes. Then run '
                        '`science input-plan <request.json>` again.')

#: What to do about a refusal that names no repair of its own, by the verb
#: that was asked. Each can be carried out as written, with the reason.
ACTION_REPAIRS = {
    'input-plan': ('Correct what the reason names, in the request file or in the workspace files the request '
                   'names, then run `science input-plan <request.json>` again.'),
    'package': ('Correct what the reason names, then run `science input-plan <request.json>` again, review what '
                'it lists, and pass its planSHA256 to `science package`.'),
    'draft': ('Correct what the reason names, in the answers file or in the workspace files the answers name, '
              'then run `science draft <operation> --answers <answers.json>` again. `science interview '
              '<operation>` shows each question and field.'),
    'publish': ('Correct what the reason names, review a fresh `science draft <operation> --answers '
                '<answers.json>`, and pass its planSHA256 to `science publish`.'),
    'sae-check': ('Correct what the reason names in the roster, then run `science sae-check <roster-path>` '
                  'again. The roster path is read from the workspace folder.'),
    'sae-show': ('Correct what the reason names, then run `science sae-show <qualification-path>` again. The '
                 'path is read from the workspace folder.'),
    'sae-pin-plan': ('Correct what the reason names, then run `science sae-pin-plan <roster-path> --experiment '
                     '<experiment>` again. The roster path is read from the workspace folder.'),
    'sae-pin': ('Correct what the reason names, review a fresh `science sae-pin-plan <roster-path> --experiment '
                '<experiment>`, and pass its planSHA256 to `science sae-pin`.'),
    'science-call': ('Correct what the reason names in the request document, then run the command again. '
                     '`science operation <operation>` shows what each action takes.'),
}
#: For an action that is not a ``science`` verb (the app and the bridge have a few).
GENERIC_REPAIR = 'Correct what the reason names, then run the command again.'
#: For a request in the wrong shape that names no repair of its own, to an
#: action that is not a ``science`` verb.
SHAPE_REPAIR = ('Use the command-line verb for this action, which builds its request. `--help` on a verb shows '
                'what it takes, and `science --help` lists the science verbs.')


def _is_science_verb(action):
    from .science_commands import VERB_SPECS
    return any(spec.verb == action for spec in VERB_SPECS)


def repair_for(exc, action):
    """The repair a declined action carries, on BOTH clients: the Python
    client's verbs below, and the Mac through the bridge. The one place it is
    chosen.

    A refusal that names its own repair keeps it. One that names none used to
    get the archive family's sentence about the custody of a remote archive,
    whatever had gone wrong. That sentence now stays where it is true (the
    :data:`CUSTODY_ACTIONS`); elsewhere the repair is about the verb that was
    asked (:data:`ACTION_REPAIRS`)."""
    own = getattr(exc, 'repair_action', None) or getattr(exc, 'repair', None)
    if (action in ('input-plan', 'package') and getattr(exc, 'code', None) == REQUEST_SHAPE_CODE
            and own == getattr(type(exc), 'repair_action', None)):
        return REQUEST_SHAPE_REPAIR
    if own and own != archives.Refusal.repair_action:
        return own
    if isinstance(exc, (archives.MalformedRequest, science_catalog.ScienceRefusal)):
        return (science_files.usage_repair(f'science {action}') if action and _is_science_verb(action)
                else SHAPE_REPAIR)
    if action in CUSTODY_ACTIONS:
        return archives.Refusal.repair_action
    if isinstance(exc, archives.PathRefusal):
        return INPUT_PATH_REPAIR
    if action in ACTION_REPAIRS:
        return ACTION_REPAIRS[action]
    if action and _is_science_verb(action):
        return (f'Correct what the reason names, then run `science {action}` again. `science {action} --help` '
                'shows what the command takes.')
    return GENERIC_REPAIR


def reason_for(exc):
    """What a declined action says happened, in words: the operating system's
    own sentence without Python's ``[Errno 2]`` in front of it, and a key that
    was not found by name instead of a bare quoted word.

    A ``KeyError`` carries whatever was looked up: a field of a record, a
    name, or a sentence someone wrote. Only a single word is said to be a key
    that was not found; anything else is the exception's own text."""
    if isinstance(exc, OSError) and exc.errno is not None and exc.strerror:
        named = ' -> '.join(str(name) for name in (exc.filename, exc.filename2) if name is not None)
        return f'{exc.strerror}: {named}' if named else str(exc.strerror)
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str):
        key = exc.args[0]
        return f"The key '{key}' was not found." if re.fullmatch(r'[\w.-]+', key) else key
    return str(exc)


#: The flag that carries a field on the command line, on every verb that
#: takes the field. Swift twin: ``DiagnosticWorkspaceCLI.flagFields``.
_FIELD_FLAGS = {'planSHA256': '--plan-sha256', 'archiveSHA256': '--sha256', 'destination': '--destination',
                'customCodeSHA256': '--custom-code-sha256', 'answersText': '--answers', 'out': '--out',
                'lensReference': '--lens-reference'}
#: The flag for a field that one verb takes as a flag and another as its
#: positional: ``science import`` takes its archive positionally, and the
#: measurement verbs their study.
_ACTION_FIELD_FLAGS = {('package', 'archivePath'): '--archive',
                       ('sae-pin-plan', 'experiment'): '--experiment', ('sae-pin', 'experiment'): '--experiment',
                       ('measurements-review', 'settingsText'): '--settings',
                       ('measurements-save', 'settingsText'): '--settings'}


def _field_name(action, field):
    """A field as a sentence names it: with its flag, where this verb takes
    it as a flag."""
    flag = _ACTION_FIELD_FLAGS.get((action, field)) or _FIELD_FLAGS.get(field)
    return f'{field} ({flag})' if flag else field


def _fields_refusal(action, lacking, unexpected):
    """A request whose fields are not the action's: which are missing or
    empty, by name, and how to get the one a review gives."""
    verb = action != 'staged-request'
    command = f'science {action}' if verb else 'The staged-request action'
    named = [_field_name(action, field) for field in lacking]
    sentences = []
    if lacking: sentences.append(f'{command} needs a nonempty {science_files.listed(named)}.')
    if unexpected: sentences.append(f'{command} does not take {science_files.listed(unexpected)}.')
    refusal = archives.MalformedRequest(' '.join(sentences))
    refusal.repair_action = (science_files.usage_repair(command, action, 'planSHA256' in lacking) if verb
                             else 'Stage the archive with science-stage, which builds this request.')
    return refusal


def workspace_action(action, payload):
    if action == 'results-export':
        from .results_commands import bridge
        return bridge(payload)
    if action == 'results-report':
        from .results_commands import report_bridge
        return report_bridge(payload)
    if action == 'results-check-choices':
        from .results_commands import check_bridge
        return check_bridge(payload)
    if action == 'setup-start':
        if not isinstance(payload, dict) or set(payload) != {'workspaceRoot', 'create'} or not isinstance(payload['workspaceRoot'], str) or not payload['workspaceRoot'] or type(payload['create']) is not bool:
            raise archives.MalformedRequest('First run requires workspaceRoot and an explicit create boolean.')
        from . import setup
        return setup.start(payload['workspaceRoot'], create=payload['create'])
    if action == 'setup-inspect':
        if not isinstance(payload, dict) or payload.keys() - {'workspaceRoot'} or ('workspaceRoot' in payload and (not isinstance(payload['workspaceRoot'], str) or not payload['workspaceRoot'])):
            raise archives.MalformedRequest('Readiness accepts only an optional workspaceRoot string.')
        from . import setup
        return setup.inspect(payload.get('workspaceRoot'))
    required = {
        'evidence-analyze': {'path'},
        'policy-list': set(), 'policy-inspect': {'path'},
        'policy-review': {'settingsText'}, 'policy-publish': {'settingsText', 'planSHA256'},
        'policy-attach-review': {'settingsText'}, 'policy-attach': {'settingsText', 'planSHA256'},
        'staged-request': {'bundleSHA256'},
        'measurements-review': {'experiment', 'settingsText'}, 'measurements-save': {'experiment', 'settingsText', 'planSHA256'},
        'probe-list': set(), 'probe-inspect': {'path'},
        'corpus-preview': {'specText'}, 'corpus-publish': {'previewID', 'planSHA256', 'destination'},
        'artifact-plan': {'descriptionFile'}, 'artifact-import': {'descriptionFile', 'planSHA256'},
        'sae-check': {'path'}, 'sae-show': {'path'},
        'sae-pin-plan': {'path', 'experiment'}, 'sae-pin': {'path', 'experiment', 'planSHA256'},
        'interview': {'operation'}, 'draft': {'operation', 'answersText'},
        'publish': {'operation', 'answersText', 'destination', 'planSHA256'},
        'input-plan': {'requestFile'}, 'package': {'requestFile', 'archivePath', 'planSHA256'},
        'import': {'archivePath', 'archiveSHA256'}, 'verify-custody': {'receiptSHA256'}, 'custody': set(),
        'report': {'path'},
    }
    if action not in required or not isinstance(payload, dict): raise archives.MalformedRequest('Unknown diagnostic workspace operation.')
    fields = required[action] | {'workspaceRoot'}
    optional = {'import': {'expectedContext'}, 'report': {'out'}, 'input-plan': {'lensReference'},
                'package': {'customCodeSHA256', 'lensReference'}}.get(action, set())
    lacking = sorted(k for k in fields if not isinstance(payload.get(k), str) or not payload[k])
    unexpected = sorted(payload.keys() - fields - optional)
    if lacking or unexpected:
        raise _fields_refusal(action, lacking, unexpected)
    if type(payload.get('lensReference', False)) is not bool:
        raise archives.MalformedRequest('lensReference is true or false.')
    root = str(Path(payload['workspaceRoot']).resolve())
    if action == 'report':
        # Reads stored JSON and writes one page outside any run folder; no model, no statistics.
        from .reports import science_report
        return science_report.render(payload['path'], root, payload.get('out'))
    if action == 'evidence-analyze':
        from ..experiment import instrumentation_evidence
        return instrumentation_evidence.inspect(payload['path'], root)
    if action.startswith('policy-'):
        from ..experiment import policy_authoring
        if action == 'policy-list': return policy_authoring.inventory(root)
        if action == 'policy-inspect': return policy_authoring.inspect(payload['path'], root)
        # A settings file that is not JSON says so as every other file does.
        # What the strict reader also refuses (a repeated key, a number that
        # is not finite) is still its own to say.
        science_files.loads(payload['settingsText'], science_files.SETTINGS)
        settings = policy_authoring.artifacts.probes.read_json(payload['settingsText'].encode())
        if action == 'policy-review': return policy_authoring.review(settings, root)
        if action == 'policy-publish': return policy_authoring.publish(settings, root, payload['planSHA256'])
        if action == 'policy-attach-review': return policy_authoring.attachment_review(settings, root)
        return policy_authoring.attach(settings, root, payload['planSHA256'])
    if action in ('measurements-review', 'measurements-save'):
        from ..experiment import probe_measurements
        settings = science_files.loads(payload['settingsText'], science_files.SETTINGS)
        if action == 'measurements-review': return probe_measurements.review(payload['experiment'], settings, root)
        return probe_measurements.save(payload['experiment'], settings, root, payload['planSHA256'])
    if action in ('probe-list', 'probe-inspect'):
        from ..experiment import probe_library
        try:
            return probe_library.inventory(root) if action == 'probe-list' else probe_library.inspect(payload['path'], root)
        except OSError as exc:
            raise probe_library.ProbeError(f'The selected probe library or file could not be read: {reason_for(exc)}') from exc
    if action == 'staged-request':
        from ..experiment.diagnostic_inputs import save_stage_reference
        return save_stage_reference(payload['bundleSHA256'], root)
    if action in ('corpus-preview', 'corpus-publish'):
        from ..experiment import corpus_preparation
        if action == 'corpus-preview':
            return corpus_preparation.preview(science_files.loads(payload['specText'], science_files.CORPUS_SPEC), root)
        return corpus_preparation.publish(payload['previewID'], payload['planSHA256'], payload['destination'], root)
    if action in ('artifact-plan', 'artifact-import'):
        from ..experiment import artifact_imports
        if action == 'artifact-plan': return artifact_imports.inspect_source(payload['descriptionFile'], root)
        return artifact_imports.publish(payload['descriptionFile'], root, payload['planSHA256'])
    if action.startswith('sae-'):
        from ..experiment import sae_authoring
        if action in ('sae-check', 'sae-show'): return sae_authoring.inspect('candidates' if action == 'sae-check' else 'qualification', payload['path'], root)
        if action == 'sae-pin-plan': return sae_authoring.pin_plan(payload['experiment'], payload['path'], root)
        return sae_authoring.pin(payload['experiment'], payload['path'], root, payload['planSHA256'])
    if action in ('interview', 'draft', 'publish'):
        from ..experiment import method_authoring
        if action == 'interview': return method_authoring.interview(payload['operation'])
        answers = science_files.loads(payload['answersText'], science_files.ANSWERS)
        if action == 'draft': return method_authoring.draft(payload['operation'], answers, root)
        return method_authoring.publish(payload['operation'], answers, root, payload['destination'], payload['planSHA256'])
    if action in ('input-plan', 'package'):
        from ..experiment import diagnostic_inputs
        # The request file is read where it was named. Both command lines
        # have located it before they get here, so a file that is not there
        # was named by a caller with no current directory (the Mac app, a web
        # service, an engine's route): the repair asks for the full path.
        request = science_files.loads(
            science_files.read_bytes(payload['requestFile'], science_files.REQUEST, full_path=True),
            science_files.REQUEST)
        # A request that refers to its lens (`--lens-reference`). Absent or
        # false is carry mode, called exactly as before the flag existed.
        mode = {'lens_reference': True} if payload.get('lensReference') is True else {}
        if action == 'input-plan': return diagnostic_inputs.plan(request, root, **mode)
        if os.path.lexists(payload['archivePath']):
            # The archive owner refuses this too, in the same sentence. It is
            # said here first so that the repair is about the archive path.
            taken = archives.Refusal('Archive destination already exists; choose a new file.')
            taken.repair_action = (f"Give {_field_name('package', 'archivePath')} a path where no file exists "
                                   'yet. The existing file was not changed.')
            raise taken
        return diagnostic_inputs.package(request, root, payload['archivePath'], payload['planSHA256'],
                                         acknowledge=payload.get('customCodeSHA256'), **mode)
    if action == 'import':
        # An archive that is not at the path given is a path to correct. What
        # is wrong with an archive that is there is custody's to say.
        science_files.locate(payload['archivePath'], science_files.ARCHIVE, full_path=True)
        return archives.import_evidence(payload['archivePath'], payload['archiveSHA256'], root, expected_context=payload.get('expectedContext'))
    if action == 'verify-custody': return {'verified': True, 'receipt': archives.verify(payload['receiptSHA256'], root), 'receiptSHA256': payload['receiptSHA256']}
    if action == 'custody': return archives.inventory(root)
    raise archives.MalformedRequest('Unknown diagnostic workspace operation.')


#: Actions only this machine's own command lines and app reach, through the
#: local bridge (``diagnostic_workspace``) and :func:`local`. They are not
#: :func:`workspace_action`'s, so no HTTP route serves them: ``lens-copy``
#: reads a second folder on this machine, which a served workspace must not
#: let a remote caller name.
LOCAL_ACTIONS = ('lens-push-plan', 'lens-record', 'lens-copy')


def bridge_action(action, payload):
    """What the local bridge runs: a :data:`LOCAL_ACTIONS` action, or any
    :func:`workspace_action`."""
    if action in LOCAL_ACTIONS:
        return _lens_action(action, payload)
    return workspace_action(action, payload)


def _lens_action(action, payload):
    """The three lens actions (``lens_transfer``). Their fields are not all
    strings, so they are checked here and not by the table above."""
    from . import lens_transfer
    fields = {'lens-push-plan': {'workspaceRoot', 'lensID', 'partMaxBytes'},
              'lens-record': {'workspaceRoot', 'lensID'},
              'lens-copy': {'workspaceRoot', 'lensID', 'fromWorkspace'}}[action]
    optional = {'planSHA256'} if action == 'lens-copy' else set()
    if (not isinstance(payload, dict) or not fields <= payload.keys() or payload.keys() - fields - optional
            or any(not isinstance(payload[k], str) or not payload[k] for k in payload.keys() - {'partMaxBytes'})):
        malformed = archives.MalformedRequest('Supply exactly the declared lens action fields.')
        malformed.repair_action = ('Use the lens verbs, which build this request: lens-push, lens-status, and '
                                   'science lens-copy.')
        raise malformed
    root = str(Path(payload['workspaceRoot']).resolve())
    if action == 'lens-push-plan':
        return lens_transfer.push_plan(root, payload['lensID'], payload['partMaxBytes'])
    if action == 'lens-record':
        return lens_transfer.lens_record(root, payload['lensID'])
    return lens_transfer.copy(root, payload['lensID'], payload['fromWorkspace'], payload.get('planSHA256'))


def roster_errors():
    """The classes the SAE roster reader and the qualification-record reader
    raise for a document that does not validate. Neither is a ``ValueError``."""
    from ..experiment import sae_candidates, sae_qualification
    return (sae_candidates.CandidateManifestError, sae_qualification.QualificationError)


def _lens_copy_arguments(invocation):
    """``science lens-copy`` says what is missing in its own words, before the
    family's one sentence for every malformed request. It also needs a named
    workspace: the family runs without one, and this verb writes into it."""
    from ..client_cli import ClientRefusal
    from . import lens_transfer
    usage = 'steerlab --root <workspace directory> science lens-copy <lensID> --from <workspace directory>'
    if len(invocation.positionals) != 1:
        raise ClientRefusal(code='usage', repair_action=usage, reason=lens_transfer.COPY_NEEDS_LENS)
    if not invocation.one('--from'):
        raise ClientRefusal(code='usage', repair_action=usage, reason=lens_transfer.COPY_NEEDS_FROM)
    if invocation.workspace_root is None:
        raise ClientRefusal(code='usage', repair_action=usage, reason=(
            'science lens-copy copies the lens into a workspace, and none was named.'))


def local(invocation):
    from ..client_cli import ClientRefusal
    from ..experiment.artifact_sources import ImportRefusal
    from ..experiment.corpus_sources import CorpusError
    if invocation.spec.verb == 'lens-copy':
        _lens_copy_arguments(invocation)
    try:
        verb = invocation.spec.verb; validate(invocation, 0 if verb in ('custody', 'probe-list', 'policy-list') else 1)
        value = invocation.positionals[0] if invocation.positionals else None
        payload = {'workspaceRoot': paths.project_root()}
        if verb.startswith('policy-'):
            if verb == 'policy-inspect': payload['path'] = value
            elif verb != 'policy-list': payload['settingsText'] = science_files.read_text(value, science_files.SETTINGS)
            if verb in ('policy-publish', 'policy-attach'): payload['planSHA256'] = invocation.one('--plan-sha256')
        if verb.startswith('measurements-'):
            payload.update(experiment=value, settingsText=science_files.read_text(invocation.one('--settings'), science_files.SETTINGS))
            if verb == 'measurements-save': payload['planSHA256'] = invocation.one('--plan-sha256')
        if verb == 'corpus-preview': payload['specText'] = science_files.read_text(value, science_files.CORPUS_SPEC)
        if verb == 'corpus-publish': payload.update(previewID=value, destination=invocation.one('--destination'), planSHA256=invocation.one('--plan-sha256'))
        if verb in ('artifact-plan', 'artifact-import'): payload['descriptionFile'] = value
        if verb == 'artifact-import': payload['planSHA256'] = invocation.one('--plan-sha256')
        if verb.startswith('sae-') or verb in ('probe-inspect', 'evidence-analyze'): payload['path'] = value
        if verb in ('sae-pin-plan', 'sae-pin'): payload['experiment'] = invocation.one('--experiment')
        if verb == 'sae-pin': payload['planSHA256'] = invocation.one('--plan-sha256')
        if verb in ('interview', 'draft', 'publish'): payload['operation'] = value
        if verb in ('draft', 'publish'): payload['answersText'] = science_files.read_text(invocation.one('--answers'), science_files.ANSWERS)
        if verb == 'publish': payload.update(destination=invocation.one('--destination'), planSHA256=invocation.one('--plan-sha256'))
        if verb in ('input-plan', 'package'):
            # Read from the caller's current directory unless absolute, and
            # handed on absolute. A file that is not there is said here, with
            # the path as typed and the path that was looked for.
            payload['requestFile'] = science_files.locate(value, science_files.REQUEST)
            if invocation.has('--lens-reference'): payload['lensReference'] = True
        if verb == 'lens-copy':
            payload.update(lensID=value, fromWorkspace=science_files.absolute(invocation.one('--from')))
            if invocation.has('--plan-sha256'): payload['planSHA256'] = invocation.one('--plan-sha256')
        if verb == 'package':
            archive = invocation.one('--archive')
            payload.update(archivePath=science_files.absolute(archive) if archive else archive,
                           planSHA256=invocation.one('--plan-sha256'))
            if invocation.has('--custom-code-sha256'): payload['customCodeSHA256'] = invocation.one('--custom-code-sha256')
        if verb == 'import': payload.update(archivePath=science_files.locate(value, science_files.ARCHIVE), archiveSHA256=invocation.one('--sha256'))
        if verb == 'verify-custody': payload['receiptSHA256'] = value
        if verb == 'report':
            payload['path'] = value
            if invocation.has('--out'): payload['out'] = invocation.one('--out')
        result = bridge_action(verb, payload)
        print(json.dumps(result, indent=2))
        if verb == 'report':
            return CLIResult(message=result['message'] + ' Open ' + result['htmlPath'] + ' in a browser.',
                             changed=result['changed'], payload=result)
        if verb == 'lens-copy':
            from . import lens_transfer
            return CLIResult(message=lens_transfer.copy_message(result), changed=result['changed'], payload=result)
        if verb == 'artifact-import':
            # A lens the workspace already held: say so, and say when its
            # converted file was put back.
            from . import lens_transfer
            found = lens_transfer.import_message(result)
            if found:
                return CLIResult(message=found, changed=result['changed'], payload=result)
            # A natural language autoencoder's import says what it did, and
            # where its tensor files go, in the answer itself: one sentence
            # for both command lines.
            if result.get('kind') == 'nla' and isinstance(result.get('message'), str):
                return CLIResult(message=result['message'], changed=result['changed'], payload=result)
        return CLIResult(message='Diagnostic workspace operation completed; custody is byte verification, not scientific qualification.',
                         changed=result.get('changed', verb in ('package', 'import')), payload=result)
    except CorpusError as exc:
        raise ClientRefusal(code=exc.code, reason=str(exc), repair_action=exc.repair_action, state='refused') from exc
    except ImportRefusal as exc:
        raise ClientRefusal(code='artifactImportRefused', reason=str(exc), repair_action=exc.repair_action, state='refused') from exc
    except (ValueError, OSError, KeyError) as exc:
        # ScienceRefusal is a ValueError, and classified with the rest.
        raise ClientRefusal(reason=reason_for(exc), repair_action=repair_for(exc, invocation.spec.verb),
                            **refusal_fields(exc)) from exc
    except Exception as exc:
        # A roster or a qualification record that does not validate. The two
        # readers raise classes of their own, which the Mac's bridge already
        # answers as a refusal and this client let through as a failure (70).
        # Only the SAE verbs read one; everything else is raised as it was.
        if not (invocation.spec.verb.startswith('sae-') and isinstance(exc, roster_errors())):
            raise
        raise ClientRefusal(reason=reason_for(exc), repair_action=repair_for(exc, invocation.spec.verb),
                            **refusal_fields(exc)) from exc


def remote(client, invocation, common):
    from ..client_cli import ClientRefusal
    # What is being done when a refusal is raised: the verb, except for the
    # one step of a runner verb that is local and not about custody.
    step = invocation.spec.verb
    try:
        validate(invocation, 1)
        verb, value = invocation.spec.verb, invocation.positionals[0]
        root = str(Path(paths.project_root()).resolve())
        changed = verb not in ('cleanup-plan', 'science-call')
        if verb == 'science-call':
            from ..experiment.science_actions import request
            document = science_files.loads(
                science_files.read_bytes(invocation.one('--request'), science_files.ACTION_REQUEST),
                science_files.ACTION_REQUEST)
            action, _, _, _ = request(value, invocation.one('--action'), document)
            changed = action['method'] != 'GET'
            result = client.science_call(value, invocation.one('--action'), document)
        elif verb == 'science-stage':
            result = client.stage_diagnostic(value, invocation.one('--sha256'))
            from ..experiment.diagnostic_inputs import save_stage_reference
            if result.get('request') != {'inputBundleSHA256': invocation.one('--sha256')}:
                raise archives.Refusal('The stage response differs from the supplied archive digest.')
            # The engine has staged the archive. What is left is a note in
            # this workspace, which the Mac writes through the bridge action
            # `staged-request`: a refusal of it is repaired in the workspace,
            # on both clients, and is not about custody.
            step = 'staged-request'
            result = {**result, **save_stage_reference(invocation.one('--sha256'), root)}
        elif verb == 'science-export': result = client.export_diagnostic(value)
        elif verb == 'science-fetch':
            client.require_http_transfer()
            reference = client.export_diagnostic(value)
            if reference['context']['jobID'] != value: raise archives.Refusal('Export belongs to another job.')
            incoming = archives.ordinary(root, '.steerlab/diagnostic-incoming', missing=True); incoming.mkdir(parents=True, exist_ok=True)
            destination = incoming / (reference['bundleSha256'] + '.tar.gz')
            if not destination.exists():
                client.download_bundle(remote_path=reference['bundlePath'], expected_sha256=reference['bundleSha256'], destination=str(destination), request_timeout=client.diagnostic_timeout)
            result = archives.import_evidence(destination, reference['bundleSha256'], root, expected_context=reference['context'])
            if result['receipt']['context'] != reference['context']: raise archives.Refusal('Imported archive origin differs from the exporting job.')
        else:
            custody = archives.verify(invocation.one('--receipt-sha256'), root)
            if custody['context']['jobID'] != value: raise archives.Refusal('Receipt belongs to another job.')
            # The endpoint's plan compares the job, its reviewed plan digest
            # (which covers the execution root), the export hash and entries,
            # and takes every root from the server itself. A valid receipt is
            # no bypass.
            result = client.diagnostic_cleanup_plan(value, custody) if verb == 'cleanup-plan' else client.diagnostic_cleanup_apply(value, custody, invocation.one('--plan-sha256'))
        print(json.dumps(result, indent=2))
        return CLIResult(message='Diagnostic transport or cleanup operation completed; inspect retained and removed paths.',
                         changed=result.get('changed', changed), payload={**common, 'response': result})
    except science_catalog.ScienceRefusal as exc:
        raise ClientRefusal(code=exc.code, reason=str(exc), repair_action=exc.repair_action) from exc
    except (ValueError, OSError, KeyError) as exc:
        # A command line in the wrong shape says so in its code (`usage`), and
        # a file that is not there in its code and its state (`notFound`, 66).
        # Everything else these verbs decline themselves keeps the family's
        # code and the state it has always had.
        missing = isinstance(exc, science_files.FileRefusal)
        code = exc.code if missing or isinstance(exc, archives.MalformedRequest) else 'diagnosticTransportRefused'
        raise ClientRefusal(code=code, reason=reason_for(exc), repair_action=repair_for(exc, step),
                            state=science_files.STATE if missing else 'blocked') from exc
