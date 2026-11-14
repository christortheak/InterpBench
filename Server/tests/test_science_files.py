"""A file a ``science`` verb is given by its path, a command line that is
incomplete, and the repair each refusal carries (public issue #21).

Three things are held here.

* **Paths.** A path typed on a science command line is read from the caller's
  current directory unless it is absolute, on both clients. The Python client
  runs in that directory. The Mac hands its work to this client in a scratch
  directory, so it makes each such path absolute first; its half is
  ``Tests/ExperimentKitTests/ScienceFilesTests.swift``.
* **A file that is not there.** It is said in words: the path as typed and
  the absolute path that was looked for, as a request in the wrong shape (64)
  with its own code and a repair that says what to give.
* **Repairs that fit.** The archive family's sentence about the custody of a
  remote archive stays on the custody verbs. Every other refusal that used to
  fall back to it gets a repair about the verb that was asked.

What both clients say is held to one file,
``prompts/fixtures/science-files/refusals.json``.
"""
import io
import json
import os
import sys
from pathlib import Path

import pytest

from steerlab_server import client_cli
from steerlab_server.client import diagnostic_commands, diagnostic_workspace, science_commands, science_files
from steerlab_server.client.reports.science_report import ReportRefusal
from steerlab_server.experiment import diagnostic_archives as archives, diagnostic_inputs, method_authoring
from test_method_authoring import answers
from test_scientific_execution import setup  # noqa: F401  (a fixture)

FIXTURE = json.loads((Path(__file__).resolve().parents[2]
                      / 'prompts/fixtures/science-files/refusals.json').read_text(encoding='utf-8'))
ROLES = {'request': science_files.REQUEST, 'archive': science_files.ARCHIVE, 'settings': science_files.SETTINGS,
         'corpusSpec': science_files.CORPUS_SPEC, 'answers': science_files.ANSWERS}
CUSTODY = archives.Refusal.repair_action
SCIENCE_VERBS = sorted(spec.verb for spec in science_commands.VERB_SPECS)


def cli(capsys, *arguments):
    capsys.readouterr()
    code = client_cli.main([*arguments, '--json'])
    return code, json.loads(capsys.readouterr().out)


def bridge(monkeypatch, capsys, action, payload):
    """One request to the process the Mac command line and app call."""
    document = {'action': action, 'payload': payload, 'clientSHA256': diagnostic_workspace.source_sha256()}
    monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps(document)))
    capsys.readouterr()
    diagnostic_workspace.main()
    return json.loads(capsys.readouterr().out)


def about_custody(repair):
    """Whether a repair is the archive family's sentence, or reads like it.
    (`science custody` is a verb, and a repair may name it.)"""
    return (repair == CUSTODY or 'custody verifies' in repair or 'remote originals' in repair
            or 'diagnostic archive' in repair)


# --- the twin fixture -------------------------------------------------------------


def test_the_sentences_are_the_fixtures():
    assert science_files.NOT_FOUND_CODE == FIXTURE['codes']['notFound']
    assert science_files.UNREADABLE_CODE == FIXTURE['codes']['unreadable']
    assert science_files.PATH_RULE == FIXTURE['pathRule']
    assert set(ROLES) == set(FIXTURE['roles'])
    for name, role in ROLES.items():
        assert (role.noun, role.repair) == (FIXTURE['roles'][name]['noun'], FIXTURE['roles'][name]['repairAction']), name
        assert role.repair.endswith(science_files.PATH_RULE) and not about_custody(role.repair), name
    for case in FIXTURE['paths']:
        assert science_files.absolute(case['typed'], case['directory']) == case['absolute'], case['note']
    made = {
        'notFound': lambda noun, case: science_files.not_found_reason(noun, case['typed'], case['absolute']),
        'empty': lambda noun, case: science_files.empty_reason(noun),
        'folder': lambda noun, case: science_files.folder_reason(noun, case['typed'], case['absolute']),
        'unreadable': lambda noun, case: science_files.unreadable_reason(noun, case['typed'], case['absolute'], case['cause']),
        'notText': lambda noun, case: science_files.not_text_reason(noun, case['typed'], case['absolute']),
    }
    assert {case['kind'] for case in FIXTURE['sentences']} == set(made)
    for case in FIXTURE['sentences']:
        assert made[case['kind']](ROLES[case['role']].noun, case) == case['reason'], case
        assert 'Errno' not in case['reason']
    assert science_files.PLAN_SOURCES == FIXTURE['planSources']
    for case in FIXTURE['usage']:
        repeated = case.get('repeated', [])
        assert science_files.usage_reason(case['command'], case['positional'], case['given'], case['missing'], repeated) == case['reason'], case['note']
        assert science_files.usage_repair(case['command'], case['verb'], science_files.PLAN_FLAG in case['missing']) == case['repairAction'], case['note']
        refusal = science_files.usage(case['command'], case['positional'], case['given'], case['missing'], repeated, verb=case['verb'])
        assert (str(refusal), refusal.repair_action, refusal.code) == (case['reason'], case['repairAction'], 'usage')
    for case in FIXTURE['pathNotes']:
        assert science_commands.path_note(*case['arguments']) == case['note']


def test_the_help_of_each_verb_that_reads_a_path_from_the_current_directory_says_so():
    purposes = {spec.verb: spec.purpose for spec in science_commands.VERB_SPECS}
    for verb, arguments in FIXTURE['pathNoteVerbs'].items():
        assert science_commands.path_note(*arguments) in purposes[verb], verb
    # And no other science verb claims it: every other path is read from the workspace.
    for verb, purpose in purposes.items():
        assert ('relative to the current directory' in purpose) == (verb in FIXTURE['pathNoteVerbs']), verb


def test_every_review_named_for_a_plan_hash_is_a_science_verb_that_gives_one():
    specs = {spec.verb: spec for spec in science_commands.VERB_SPECS}
    needing = {verb for verb, spec in specs.items() if science_files.PLAN_FLAG in spec.required_flags}
    assert needing == set(science_files.PLAN_SOURCES)
    for verb, source in science_files.PLAN_SOURCES.items():
        family, review = source.split()[:2]
        assert family == 'science' and review in specs, verb
        assert science_files.PLAN_FLAG not in specs[review].required_flags, verb


# --- paths: read from the caller's current directory ------------------------------


@pytest.fixture
def battery(setup, tmp_path, monkeypatch):  # noqa: F811
    """A workspace with one valid request, published where `science publish`
    puts one, and a second directory that is not the workspace."""
    root, request, _ = setup
    file = root / 'requests/pilot/request.json'
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(request))
    elsewhere = root.parent / (root.name + '-elsewhere')
    elsewhere.mkdir()
    return root.resolve(), file.resolve(), elsewhere.resolve()


def test_a_relative_request_file_is_read_from_the_current_directory(battery, monkeypatch, capsys):
    root, file, elsewhere = battery
    # From the workspace root, as public issue #21 ran it.
    monkeypatch.chdir(root)
    code, planned = cli(capsys, '--root', str(root), 'science', 'input-plan', 'requests/pilot/request.json')
    assert code == 0, planned
    # From any other directory: relative to that directory, not to the workspace.
    monkeypatch.chdir(file.parent)
    code, again = cli(capsys, '--root', str(root), 'science', 'input-plan', 'request.json')
    assert code == 0 and again['result']['planSHA256'] == planned['result']['planSHA256']
    monkeypatch.chdir(elsewhere)
    code, absolute = cli(capsys, '--root', str(root), 'science', 'input-plan', str(file))
    assert code == 0 and absolute['result']['planSHA256'] == planned['result']['planSHA256']
    code, refused = cli(capsys, '--root', str(root), 'science', 'input-plan', 'requests/pilot/request.json')
    assert (code, refused['state'], refused['error']['code']) == (64, 'blocked', 'inputFileNotFound')
    looked = str(elsewhere / 'requests/pilot/request.json')
    assert refused['error']['reason'] == (
        f'No request file was found at requests/pilot/request.json (looked for at {looked}).')
    assert refused['error']['repairAction'] == science_files.REQUEST.repair


def test_a_relative_archive_is_written_in_the_current_directory(battery, monkeypatch, capsys):
    root, file, elsewhere = battery
    monkeypatch.chdir(elsewhere)
    code, planned = cli(capsys, '--root', str(root), 'science', 'input-plan', str(file))
    assert code == 0
    # Named the long way round: the answer gives the path the Mac gives, with the dots folded.
    code, packed = cli(capsys, '--root', str(root), 'science', 'package', str(file),
                       '--archive', 'out/../out/request.tar.gz', '--plan-sha256', planned['result']['planSHA256'])
    assert code == 0, packed
    assert packed['result']['bundlePath'] == str(elsewhere / 'out/request.tar.gz')
    assert (elsewhere / 'out/request.tar.gz').is_file() and not (root / 'out').exists()


#: Each verb that reads a file named on its command line, with the role the
#: file plays: the arguments before the path, and those after it.
READ_HERE = [
    ('request', ['input-plan'], []),
    ('request', ['package'], ['--archive', 'packed.tar.gz', '--plan-sha256', 'a' * 64]),
    ('archive', ['import'], ['--sha256', 'a' * 64]),
    ('settings', ['policy-review'], []),
    ('settings', ['policy-publish'], ['--plan-sha256', 'a' * 64]),
    ('settings', ['policy-attach-review'], []),
    ('settings', ['policy-attach'], ['--plan-sha256', 'a' * 64]),
    ('settings', ['measurements-review', 'a-study', '--settings'], []),
    ('settings', ['measurements-save', 'a-study', '--plan-sha256', 'a' * 64, '--settings'], []),
    ('corpusSpec', ['corpus-preview'], []),
    ('answers', ['draft', 'jlens-fit', '--answers'], []),
    ('answers', ['publish', 'jlens-fit', '--destination', 'requests/new', '--plan-sha256', 'a' * 64, '--answers'], []),
]


@pytest.mark.parametrize('role, before, after', READ_HERE, ids=[case[1][0] for case in READ_HERE])
def test_every_file_a_science_verb_reads_is_found_from_the_current_directory(role, before, after, tmp_path,
                                                                             monkeypatch, capsys):
    root = tmp_path / 'workspace'
    (root / 'runs').mkdir(parents=True)
    here = tmp_path / 'here'
    (here / 'inputs').mkdir(parents=True)
    # Not what any of these verbs can use, so each refuses about the CONTENT:
    # that it was read at all is what this test is about.
    (here / 'inputs/given.json').write_text('{"not": "what this verb takes"}')
    arguments = ['--root', str(root), 'science', *before, 'inputs/given.json', *after]
    noun = ROLES[role].noun

    monkeypatch.chdir(here)
    code, found = cli(capsys, *arguments)
    assert code != 0 and found['error']['code'] not in ('inputFileNotFound', 'inputFileUnreadable'), found
    assert 'inputs/given.json' not in found['error']['reason'] or 'looked for' not in found['error']['reason']

    monkeypatch.chdir(root)       # the file is not under the workspace: a relative path is not read from there
    code, missing = cli(capsys, *arguments)
    assert (code, missing['state'], missing['error']['code']) == (64, 'blocked', 'inputFileNotFound'), missing
    assert missing['error']['reason'] == (
        f"No {noun} was found at inputs/given.json (looked for at {root.resolve() / 'inputs/given.json'}).")
    assert missing['error']['repairAction'] == ROLES[role].repair
    assert 'Errno' not in missing['error']['reason'] and not about_custody(missing['error']['repairAction'])


def test_the_runner_verb_that_reads_a_request_document_says_the_same(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    code, refused = cli(capsys, '--root', str(root), 'runner', 'science-call', 'jspace', '--action', 'post-science-plan',
                        '--request', 'call.json', '--runner', 'http://127.0.0.1:9')
    assert (code, refused['state'], refused['error']['code']) == (64, 'blocked', 'inputFileNotFound'), refused
    assert refused['error']['reason'] == (
        f"No request document was found at call.json (looked for at {tmp_path.resolve() / 'call.json'}).")
    assert refused['error']['repairAction'] == science_files.ACTION_REQUEST.repair


# --- a file that is not there, or cannot be read ----------------------------------


def test_a_missing_or_unreadable_file_is_said_in_words(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    (root / 'requests').mkdir(parents=True)
    monkeypatch.chdir(root)
    base = ['--root', str(root), 'science', 'input-plan']
    absolute = str(tmp_path / 'nowhere/request.json')

    def refused(path):
        code, document = cli(capsys, *base, path)
        assert (code, document['state']) == (64, 'blocked'), document
        assert 'Errno' not in document['error']['reason']
        assert document['error']['repairAction'] == science_files.REQUEST.repair
        return document['error']['code'], document['error']['reason']

    # An absolute path is named once.
    assert refused(absolute) == ('inputFileNotFound', f'No request file was found at {absolute}.')
    assert refused('requests') == ('inputFileUnreadable', (
        f"The request file must be a file, and requests (looked for at {root.resolve() / 'requests'}) is a folder."))
    # An empty path is said the way the Mac says it, before any field is checked.
    assert refused('') == ('inputFileNotFound', 'No request file was named: the path given is empty.')
    code, document = cli(capsys, '--root', str(root), 'science', 'import', '', '--sha256', 'a' * 64)
    assert (code, document['error']['code'], document['error']['reason']) == (
        64, 'inputFileNotFound', 'No evidence archive was named: the path given is empty.')

    locked = root / 'locked.json'
    locked.write_text('{}')
    locked.chmod(0)
    try:
        if not os.access(locked, os.R_OK):      # an administrator can read anything
            assert refused('locked.json') == ('inputFileUnreadable', (
                f'The request file at locked.json (looked for at {locked.resolve()}) could not be read: '
                'Permission denied.'))
    finally:
        locked.chmod(0o600)

    (root / 'binary.json').write_bytes(b'\xff\xfe\x00not text')
    code, document = cli(capsys, '--root', str(root), 'science', 'policy-review', 'binary.json')
    assert (code, document['error']['code']) == (64, 'inputFileUnreadable')
    assert document['error']['reason'] == (
        f"The settings file at binary.json (looked for at {root.resolve() / 'binary.json'}) is not UTF-8 text.")


def test_the_bridge_says_a_missing_file_the_same_way(tmp_path, monkeypatch, capsys):
    """What the Mac receives when the file it named is not there: the same
    code and sentence, and the state that makes it a 64."""
    root = tmp_path / 'workspace'
    root.mkdir()
    missing = str(tmp_path / 'requests/request.json')
    answer = bridge(monkeypatch, capsys, 'input-plan', {'workspaceRoot': str(root), 'requestFile': missing})
    assert (answer['ok'], answer['state'], answer['code']) == (False, 'blocked', 'inputFileNotFound')
    assert answer['reason'] == f'No request file was found at {missing}.'
    assert answer['repairAction'] == science_files.REQUEST.repair
    archive = str(tmp_path / 'evidence.tar.gz')
    answer = bridge(monkeypatch, capsys, 'import',
                    {'workspaceRoot': str(root), 'archivePath': archive, 'archiveSHA256': 'a' * 64})
    assert (answer['state'], answer['code'], answer['reason']) == (
        'blocked', 'inputFileNotFound', f'No evidence archive was found at {archive}.')
    assert answer['repairAction'] == science_files.ARCHIVE.repair


def test_a_file_that_is_not_json_keeps_its_code_and_gets_its_own_sentence(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    monkeypatch.chdir(root)
    (root / 'broken.json').write_text('{not json')
    expected = 'Expecting property name enclosed in double quotes at line 1, column 2'
    for arguments, noun in ((['input-plan', 'broken.json'], 'request file'),
                            (['draft', 'jlens-fit', '--answers', 'broken.json'], 'answers file'),
                            (['measurements-review', 'a-study', '--settings', 'broken.json'], 'settings file'),
                            (['corpus-preview', 'broken.json'], 'corpus specification')):
        code, refused = cli(capsys, '--root', str(root), 'science', *arguments)
        # Refused (65) under the family's code, as before: only the words are new.
        assert (code, refused['state'], refused['error']['code']) == (65, 'refused', 'diagnosticTransportRefused'), arguments
        assert refused['error']['reason'] == f'The {noun} is not valid JSON ({expected}).'
        assert refused['error']['repairAction'] == f'Correct the JSON in the {noun}, then run the command again.'


# --- repairs that fit ------------------------------------------------------------


def test_the_custody_sentence_stays_on_the_custody_verbs_and_nowhere_else():
    declined = (archives.Refusal('something was declined'), archives.PathRefusal('Required input or output is missing: x'),
                ValueError('a bare value error'), FileNotFoundError(2, 'No such file or directory', '/nowhere'),
                KeyError('path'))
    assert diagnostic_commands.CUSTODY_ACTIONS == {
        'import', 'verify-custody', 'custody', 'science-stage', 'science-export', 'science-fetch',
        'cleanup-plan', 'cleanup-apply'}
    for action in diagnostic_commands.CUSTODY_ACTIONS:
        for exc in declined:
            assert diagnostic_commands.repair_for(exc, action) == CUSTODY, (action, exc)
    others = [verb for verb in SCIENCE_VERBS if verb not in diagnostic_commands.CUSTODY_ACTIONS]
    assert len(others) > 20
    for action in [*others, 'science-call', 'staged-request', 'results-export', None]:
        for exc in declined:
            repair = diagnostic_commands.repair_for(exc, action)
            assert repair and not about_custody(repair), (action, exc, repair)
    # A verb with its own sentence names itself; any other science verb is named too.
    for action, repair in diagnostic_commands.ACTION_REPAIRS.items():
        assert diagnostic_commands.repair_for(ValueError('x'), action) == repair
    assert set(diagnostic_commands.ACTION_REPAIRS) - {'science-call'} <= set(SCIENCE_VERBS)
    assert 'science evidence-analyze' in diagnostic_commands.repair_for(ValueError('x'), 'evidence-analyze')
    assert diagnostic_commands.repair_for(ValueError('x'), 'staged-request') == diagnostic_commands.GENERIC_REPAIR


def test_a_refusal_that_names_its_own_repair_keeps_it_on_every_verb():
    own = ReportRefusal('no report here', 'give a run folder')
    for action in ('report', 'import', 'input-plan', 'science-fetch', None):
        assert diagnostic_commands.repair_for(own, action) == 'give a run folder'
    claim = FileExistsError(17, 'An empty publication directory already exists', '/somewhere')
    claim.repair_action = 'Confirm that no publisher is live.'
    assert diagnostic_commands.repair_for(claim, 'science-fetch') == 'Confirm that no publisher is live.'


def test_a_missing_input_in_the_workspace_gets_a_repair_about_the_workspace():
    missing = archives.PathRefusal('Required input or output is missing: prompts/batteries/example.jsonl')
    for action in ('input-plan', 'package', 'draft', 'sae-check'):
        assert diagnostic_commands.repair_for(missing, action) == diagnostic_commands.INPUT_PATH_REPAIR
    assert 'read from the workspace folder' in diagnostic_commands.INPUT_PATH_REPAIR


def test_a_request_the_planner_cannot_read_is_repaired_in_the_request(battery, monkeypatch, capsys):
    from steerlab_server.api.scientific_execution import ScientificRefusal
    root, file, _ = battery
    file.write_text(json.dumps({'operation': 'no-such-operation', 'parameters': {}}))
    monkeypatch.chdir(root)
    code, refused = cli(capsys, '--root', str(root), 'science', 'input-plan', 'requests/pilot/request.json')
    assert (code, refused['error']['code']) == (65, 'scientificExecutionRefused')
    assert refused['error']['repairAction'] == diagnostic_commands.REQUEST_SHAPE_REPAIR
    assert 'runner' not in refused['error']['repairAction'] and 'restage' not in refused['error']['repairAction']
    # Only where nothing has been staged yet; on a runner verb the class's own repair is the right one.
    shape = ScientificRefusal('Supply exactly operation and parameters.')
    assert diagnostic_commands.repair_for(shape, 'package') == diagnostic_commands.REQUEST_SHAPE_REPAIR
    assert diagnostic_commands.repair_for(shape, 'science-call') == ScientificRefusal.repair_action


def test_a_reason_is_said_in_words():
    plain = diagnostic_commands.reason_for(FileNotFoundError(2, 'No such file or directory', '/work/roster.json'))
    assert plain == 'No such file or directory: /work/roster.json'
    moved = diagnostic_commands.reason_for(OSError(18, 'Cross-device link', '/a', None, '/b'))
    assert moved == 'Cross-device link: /a -> /b'
    assert diagnostic_commands.reason_for(KeyError('path')) == "A record this command read has no 'path' field."
    assert diagnostic_commands.reason_for(archives.Refusal('Invalid receipt digest.')) == 'Invalid receipt digest.'
    assert diagnostic_commands.reason_for(OSError('a sentence of its own')) == 'a sentence of its own'


# --- a command line that is incomplete -------------------------------------------


def test_an_empty_plan_hash_says_where_the_hash_comes_from(battery, monkeypatch, capsys):
    root, file, _ = battery
    monkeypatch.chdir(root)
    code, refused = cli(capsys, '--root', str(root), 'science', 'package', str(file),
                        '--archive', 'out.tar.gz', '--plan-sha256', '')
    assert (code, refused['state'], refused['error']['code']) == (64, 'blocked', 'usage')
    assert refused['error']['reason'] == 'science package needs a nonempty planSHA256 (--plan-sha256).'
    assert refused['error']['repairAction'] == (
        'Run `science input-plan <request.json>`, review what it shows, and pass its planSHA256 as --plan-sha256. '
        '`science package --help` shows everything the command takes.')
    assert not (root / 'out.tar.gz').exists()


def test_a_command_line_that_lacks_something_names_it(battery, monkeypatch, capsys):
    root, file, _ = battery
    monkeypatch.chdir(root)

    def refused(*arguments):
        code, document = cli(capsys, '--root', str(root), 'science', *arguments)
        assert (code, document['state'], document['error']['code']) == (64, 'blocked', 'usage'), document
        assert not about_custody(document['error']['repairAction'])
        return document['error']['reason'], document['error']['repairAction']

    assert refused('package', str(file)) == (
        'science package needs --archive and --plan-sha256.',
        'Run `science input-plan <request.json>`, review what it shows, and pass its planSHA256 as --plan-sha256. '
        '`science package --help` shows everything the command takes.')
    assert refused('input-plan') == (
        'science input-plan takes one <request.json>, and none was given.',
        '`science input-plan --help` shows everything the command takes.')
    assert refused('custody', 'extra') == (
        'science custody takes no positional argument, and 1 was given.',
        '`science custody --help` shows everything the command takes.')
    # A custody verb's usage error is a usage error: it names the flag, not the archive.
    assert refused('import', 'evidence.tar.gz') == (
        'science import needs --sha256.', '`science import --help` shows everything the command takes.')
    assert refused('package', str(file), '--archive', 'a.tar.gz', '--plan-sha256', 'a' * 64, '--plan-sha256', 'b' * 64)[0] == (
        '--plan-sha256 was given more than once.')


def test_a_request_with_the_wrong_fields_names_them(tmp_path):
    root = str(tmp_path)
    with pytest.raises(archives.MalformedRequest) as caught:
        diagnostic_commands.workspace_action('publish', {'workspaceRoot': root, 'operation': 'jlens-fit', 'planSHA256': '',
                                                         'surprise': 'x'})
    assert str(caught.value) == ('science publish needs a nonempty answersText, destination (--destination), and '
                                 'planSHA256 (--plan-sha256). science publish does not take surprise.')
    assert caught.value.repair_action == (
        'Run `science draft <operation> --answers <answers.json>`, review what it shows, and pass its planSHA256 '
        'as --plan-sha256. `science publish --help` shows everything the command takes.')
    with pytest.raises(archives.MalformedRequest) as caught:
        diagnostic_commands.workspace_action('staged-request', {'workspaceRoot': root})
    assert str(caught.value) == 'The staged-request action needs a nonempty bundleSHA256.'
    assert caught.value.repair_action == 'Stage the archive with science-stage, which builds this request.'
    # A request in the wrong shape that names no repair of its own is sent to the verbs.
    unknown = archives.MalformedRequest('Unknown diagnostic workspace operation.')
    assert diagnostic_commands.repair_for(unknown, 'no-such-action') == diagnostic_commands.SHAPE_REPAIR
    assert diagnostic_commands.repair_for(unknown, 'import') == '`science import --help` shows everything the command takes.'


def test_a_runner_verb_that_lacks_a_flag_is_a_usage_error(tmp_path, capsys):
    code, refused = cli(capsys, '--root', str(tmp_path), 'runner', 'science-stage', '/staged/request.tar.gz',
                        '--runner', 'http://127.0.0.1:9')
    assert (code, refused['state'], refused['error']['code']) == (64, 'blocked', 'usage'), refused
    assert refused['error']['reason'] == 'runner science-stage needs --sha256.'
    assert refused['error']['repairAction'] == '`runner science-stage --help` shows everything the command takes.'


# --- the refusals a verb makes about its own step --------------------------------


def test_packaging_refusals_are_repaired_at_the_step_that_went_wrong(battery, monkeypatch, capsys):
    root, file, elsewhere = battery
    monkeypatch.chdir(elsewhere)
    base = ['--root', str(root), 'science']
    code, planned = cli(capsys, *base, 'input-plan', str(file))
    assert code == 0
    digest = planned['result']['planSHA256']

    code, refused = cli(capsys, *base, 'package', str(file), '--archive', 'one.tar.gz', '--plan-sha256', '0' * 64)
    assert (code, refused['state'], refused['error']['code']) == (65, 'refused', 'diagnosticTransportRefused')
    assert refused['error']['reason'] == 'Input source plan changed; re-review before packaging.'
    assert refused['error']['repairAction'] == diagnostic_inputs.PlanChanged.repair_action
    assert 'science input-plan <request.json>' in refused['error']['repairAction']

    (elsewhere / 'taken.tar.gz').write_text('already here')
    code, refused = cli(capsys, *base, 'package', str(file), '--archive', 'taken.tar.gz', '--plan-sha256', digest)
    assert (code, refused['error']['code']) == (65, 'diagnosticTransportRefused')
    assert refused['error']['reason'] == 'Archive destination already exists; choose a new file.'
    assert refused['error']['repairAction'] == (
        'Give --archive a path where no file exists yet. The existing file was not changed.')
    assert (elsewhere / 'taken.tar.gz').read_text() == 'already here'

    # An input the request names that is not in the workspace.
    (root / 'prompts/batteries/example.jsonl').unlink()
    code, refused = cli(capsys, *base, 'input-plan', str(file))
    assert (code, refused['error']['code']) == (65, 'diagnosticTransportRefused')
    assert refused['error']['reason'] == 'Required input or output is missing: prompts/batteries/example.jsonl'
    assert refused['error']['repairAction'] == diagnostic_commands.INPUT_PATH_REPAIR


def test_authoring_refusals_are_repaired_at_the_step_that_went_wrong(setup, monkeypatch, capsys):  # noqa: F811
    root, _, _ = setup
    monkeypatch.chdir(root)
    base = ['--root', str(root), 'science']

    code, refused = cli(capsys, *base, 'interview', 'no-such-operation')
    assert (code, refused['error']['code']) == (65, 'diagnosticTransportRefused')
    assert refused['error']['reason'] == 'Choose a method with a shipped authoring interview.'
    repair = refused['error']['repairAction']
    assert repair.startswith('Name one of the operations that has an interview: ') and ', and ' in repair
    assert all(name in repair for name in ('jlens-fit', 'optvec-geometry', 'jspace'))

    (root / 'answers.json').write_text('{}')
    code, refused = cli(capsys, *base, 'draft', 'optvec-geometry', '--answers', 'answers.json')
    assert code == 65 and refused['error']['reason'].startswith('Supply the complete interview answer document')
    assert refused['error']['repairAction'] == diagnostic_commands.ACTION_REPAIRS['draft']

    document = answers(root)
    plan = method_authoring.draft('optvec-geometry', document, root)
    for destination, said in (('runs/record', 'Give --destination as requests/<new-name>'),):
        with pytest.raises(method_authoring.AuthoringRefusal) as caught:
            method_authoring.publish('optvec-geometry', document, root, destination, plan['planSHA256'])
        assert caught.value.repair_action.startswith(said) and caught.value.code == 'diagnosticTransportRefused'
    method_authoring.publish('optvec-geometry', document, root, 'requests/geometry', plan['planSHA256'])
    with pytest.raises(method_authoring.AuthoringRefusal) as caught:
        method_authoring.publish('optvec-geometry', document, root, 'requests/geometry', plan['planSHA256'])
    assert str(caught.value) == 'Request destination exists; publish a new version.'
    assert caught.value.repair_action == (
        'Give --destination a new name under requests/. The request already published there was not changed.')
    with pytest.raises(method_authoring.AuthoringRefusal) as caught:
        method_authoring.publish('optvec-geometry', document, root, 'requests/second', '0' * 64)
    assert 'science draft <operation> --answers <answers.json>' in caught.value.repair_action
    for refusal in (caught.value,):
        assert diagnostic_commands.repair_for(refusal, 'publish') == refusal.repair_action


def test_the_note_of_a_staged_request_is_repaired_where_it_is_written(tmp_path):
    with pytest.raises(diagnostic_inputs.StagedRequestRefusal) as caught:
        diagnostic_inputs.save_stage_reference('not-a-digest', tmp_path)
    assert str(caught.value) == 'Use the inputBundleSHA256 returned by staging.'
    assert 'science-stage' in caught.value.repair_action and not about_custody(caught.value.repair_action)
    digest = 'c' * 64
    saved = diagnostic_inputs.save_stage_reference(digest, tmp_path)
    Path(saved['localRequestPath']).write_text('{"inputBundleSHA256": "another"}')
    with pytest.raises(diagnostic_inputs.StagedRequestRefusal) as caught:
        diagnostic_inputs.save_stage_reference(digest, tmp_path)
    assert str(caught.value) == 'The saved staged request differs; inspect it before planning.'
    assert caught.value.repair_action.startswith(f'Inspect .steerlab/diagnostic-requests/{digest}.json in the workspace.')
    # On the runner verb that stages, this repair is the one shown, not the family's.
    assert diagnostic_commands.repair_for(caught.value, 'science-stage') == caught.value.repair_action


def test_custody_refusals_keep_the_custody_sentence_on_both_clients(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    code, refused = cli(capsys, '--root', str(root), 'science', 'verify-custody', 'b' * 64)
    assert (code, refused['state'], refused['error']['code']) == (65, 'refused', 'diagnosticTransportRefused')
    assert refused['error']['repairAction'] == CUSTODY
    answer = bridge(monkeypatch, capsys, 'verify-custody', {'workspaceRoot': str(root), 'receiptSHA256': 'b' * 64})
    assert (answer['state'], answer['code'], answer['repairAction']) == ('refused', 'diagnosticTransportRefused', CUSTODY)
    # An archive that is there and is not one: what is wrong with it is custody's to say.
    archive = tmp_path / 'evidence.tar.gz'
    archive.write_bytes(b'not an archive')
    answer = bridge(monkeypatch, capsys, 'import',
                    {'workspaceRoot': str(root), 'archivePath': str(archive), 'archiveSHA256': 'a' * 64})
    assert (answer['state'], answer['code'], answer['repairAction']) == ('refused', 'diagnosticTransportRefused', CUSTODY)


def test_the_bridge_chooses_the_repair_where_the_client_does(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    answer = bridge(monkeypatch, capsys, 'interview', {'workspaceRoot': str(root), 'operation': 'no-such-operation'})
    assert (answer['state'], answer['code']) == ('refused', 'diagnosticTransportRefused')
    assert answer['repairAction'].startswith('Name one of the operations that has an interview: ')
    answer = bridge(monkeypatch, capsys, 'sae-check', {'workspaceRoot': str(root), 'path': 'prompts/roster.json'})
    assert answer['state'] == 'refused' and answer['repairAction'] == diagnostic_commands.INPUT_PATH_REPAIR
    answer = bridge(monkeypatch, capsys, 'package', {'workspaceRoot': str(root), 'requestFile': str(root / 'r.json'),
                                                      'archivePath': str(root / 'a.tar.gz'), 'planSHA256': ''})
    assert (answer['state'], answer['code']) == ('blocked', 'usage')
    assert answer['reason'] == 'science package needs a nonempty planSHA256 (--plan-sha256).'
    assert answer['repairAction'].startswith('Run `science input-plan <request.json>`')
