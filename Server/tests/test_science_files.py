"""A file a ``science`` verb is given by its path, a command line that is
incomplete, and the repair each refusal carries (public issue #21).

Three things are held here.

* **Paths.** A path typed on a science command line is read from the caller's
  current directory unless it is absolute, on both clients. The Python client
  runs in that directory. The Mac hands its work to this client in a scratch
  directory, so it makes each such path absolute first; its half is
  ``Tests/ExperimentKitTests/ScienceFilesTests.swift``.
* **A file that is not there.** It is said in words: the path as typed and
  the absolute path that was looked for, as ``notFound`` (66), the state a
  missing file has everywhere else, with its own code and a repair that says
  what to give.
* **Repairs that fit.** The archive family's sentence about the custody of a
  remote archive stays on the custody verbs. Every other refusal that used to
  fall back to it gets a repair about the verb that was asked.

What both clients say is held to one file,
``prompts/fixtures/science-files/refusals.json``.
"""
import contextlib
import io
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from steerlab_server import cli_envelope, client_cli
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


def test_the_sentences_are_the_fixtures(monkeypatch):
    assert science_files.NOT_FOUND_CODE == FIXTURE['codes']['notFound']
    assert science_files.UNREADABLE_CODE == FIXTURE['codes']['unreadable']
    # A file that is not there is `notFound`, 66: the state a missing file has everywhere else.
    assert science_files.STATE == science_files.FileRefusal.state == FIXTURE['state']
    assert cli_envelope.STATE_EXIT_CODES[science_files.STATE] == FIXTURE['exit'] == 66
    assert science_files.PATH_RULE == FIXTURE['pathRule']
    assert science_files.UNKNOWN_CAUSE == FIXTURE['unknownCause']
    assert set(ROLES) == set(FIXTURE['roles'])
    for name, role in ROLES.items():
        assert (role.noun, role.repair) == (FIXTURE['roles'][name]['noun'], FIXTURE['roles'][name]['repairAction']), name
        assert role.repair.endswith(science_files.PATH_RULE) and not about_custody(role.repair), name
        # What a caller with no current directory is told: the full path, and nothing about a directory.
        assert role.full_path_repair == FIXTURE['roles'][name]['fullPathRepairAction'], name
        assert 'current directory' not in role.full_path_repair and 'full path' in role.full_path_repair, name
    for case in FIXTURE['paths']:
        monkeypatch.setenv('HOME', case.get('home', '/unused/house'))
        assert science_files.absolute(case['typed'], case['directory']) == case['absolute'], case['note']
    made = {
        'notFound': lambda noun, case: science_files.not_found_reason(noun, case['typed'], case['absolute']),
        'empty': lambda noun, case: science_files.empty_reason(noun),
        'folder': lambda noun, case: science_files.folder_reason(noun, case['typed'], case['absolute']),
        'notRegular': lambda noun, case: science_files.not_regular_reason(noun, case['typed'], case['absolute']),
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
    assert (code, refused['state'], refused['error']['code']) == (66, 'notFound', 'inputFileNotFound')
    looked = str(elsewhere / 'requests/pilot/request.json')
    assert refused['error']['reason'] == (
        f'No request file was found at requests/pilot/request.json (looked for at {looked}).')
    assert refused['error']['repairAction'] == science_files.REQUEST.repair


def test_a_relative_archive_is_written_in_the_current_directory(battery, monkeypatch, capsys):
    root, file, elsewhere = battery
    monkeypatch.chdir(elsewhere)
    code, planned = cli(capsys, '--root', str(root), 'science', 'input-plan', str(file))
    assert code == 0
    code, packed = cli(capsys, '--root', str(root), 'science', 'package', str(file),
                       '--archive', './out//request.tar.gz', '--plan-sha256', planned['result']['planSHA256'])
    assert code == 0, packed
    assert packed['result']['bundlePath'] == str(elsewhere / 'out/request.tar.gz')
    assert (elsewhere / 'out/request.tar.gz').is_file() and not (root / 'out').exists()
    # `~` is the home folder, as it is on the Mac: it used to be a folder named `~` in the current directory.
    home = elsewhere / 'a-home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    code, packed = cli(capsys, '--root', str(root), 'science', 'package', str(file),
                       '--archive', '~/request.tar.gz', '--plan-sha256', planned['result']['planSHA256'])
    assert code == 0, packed
    assert packed['result']['bundlePath'] == str(home / 'request.tar.gz')
    assert (home / 'request.tar.gz').is_file() and not (elsewhere / '~').exists()


def test_a_path_through_a_symbolic_link_names_the_file_the_system_resolves(battery, monkeypatch, capsys):
    """`link/../file` is the file beside the folder the link points at. Folding
    the two dots as text names another file, in the caller's own directory."""
    root, file, elsewhere = battery
    (elsewhere / 'link').symlink_to(file.parent, target_is_directory=True)      # -> <workspace>/requests/pilot
    beside = file.parent.parent / 'beside.json'                                  # <workspace>/requests/beside.json
    beside.write_text(file.read_text())
    monkeypatch.chdir(elsewhere)
    assert os.path.exists('link/../beside.json') and not (elsewhere / 'beside.json').exists()
    assert science_files.absolute('link/../beside.json') == str(elsewhere / 'link/../beside.json')
    code, planned = cli(capsys, '--root', str(root), 'science', 'input-plan', 'link/../beside.json')
    assert code == 0, planned
    # An absolute path with the same two dots in it is used as it was typed.
    code, again = cli(capsys, '--root', str(root), 'science', 'input-plan', str(elsewhere / 'link/../beside.json'))
    assert code == 0 and again['result']['planSHA256'] == planned['result']['planSHA256']
    # And an archive is written where the system resolves the path, not beside the link.
    code, packed = cli(capsys, '--root', str(root), 'science', 'package', 'link/../beside.json',
                       '--archive', 'link/../packed.tar.gz', '--plan-sha256', planned['result']['planSHA256'])
    assert code == 0, packed
    assert (file.parent.parent / 'packed.tar.gz').is_file() and not (elsewhere / 'packed.tar.gz').exists()
    assert packed['result']['bundlePath'] == str(elsewhere / 'link/../packed.tar.gz')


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
    assert (code, missing['state'], missing['error']['code']) == (66, 'notFound', 'inputFileNotFound'), missing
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
    assert (code, refused['state'], refused['error']['code']) == (66, 'notFound', 'inputFileNotFound'), refused
    assert refused['error']['reason'] == (
        f"No request document was found at call.json (looked for at {tmp_path.resolve() / 'call.json'}).")
    assert refused['error']['repairAction'] == science_files.ACTION_REQUEST.repair


def test_the_runner_verbs_that_read_a_request_file_say_the_same(tmp_path, monkeypatch, capsys):
    """`runner science-plan` and `runner science-submit` read a request file
    too. A missing one was `usage` (64) with Python's `[Errno 2] ...` in the
    sentence; it is the family's `inputFileNotFound` (66), as on the Mac,
    whose `remote science-plan` has always answered 66 for it."""
    root = tmp_path / 'workspace'
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    for verb, extra in (('science-plan', []), ('science-submit', ['--plan-sha256', 'a' * 64])):
        code, refused = cli(capsys, '--root', str(root), 'runner', verb, 'requests/none.json',
                            '--runner', 'http://127.0.0.1:9', *extra)
        assert (code, refused['state'], refused['error']['code']) == (66, 'notFound', 'inputFileNotFound'), refused
        assert refused['error']['reason'] == (
            'No request file was found at requests/none.json (looked for at '
            f"{tmp_path.resolve() / 'requests/none.json'}).")
        assert 'Errno' not in refused['error']['reason']
        assert refused['error']['repairAction'] == science_files.RUNNER_REQUEST.repair
        assert 'localRequestPath' in refused['error']['repairAction']
    # A file that is there and is not JSON keeps this verb's code, and says which file.
    (tmp_path / 'broken.json').write_text('{bad')
    code, refused = cli(capsys, '--root', str(root), 'runner', 'science-plan', 'broken.json',
                        '--runner', 'http://127.0.0.1:9')
    assert (code, refused['state'], refused['error']['code']) == (64, 'blocked', 'usage'), refused
    assert refused['error']['reason'].startswith('The request file is not valid JSON (')
    assert refused['error']['repairAction'] == 'Correct the JSON in the request file, then run the command again.'


def test_bytes_no_json_reader_can_decode_are_said_in_words():
    """`json.loads` raises a `ValueError` that is not a `JSONDecodeError` for
    bytes it cannot decode. The sentence then has no line or column to give."""
    with pytest.raises(science_files.NotJSON) as caught:
        science_files.loads(b'\x80{"a": 1}', science_files.REQUEST)
    assert str(caught.value) == (
        'The request file is not valid JSON (its bytes are not text a JSON reader can decode).')
    assert caught.value.repair_action == 'Correct the JSON in the request file, then run the command again.'


def test_the_folder_a_lens_is_copied_from_is_read_from_the_current_directory(tmp_path, monkeypatch, capsys):
    """`science lens-copy --from <folder>` is a typed path like the others:
    the folder handed on is the caller's directory joined to what was typed,
    with two dots left for the operating system."""
    root = tmp_path / 'workspace'
    root.mkdir()
    here = tmp_path / 'somewhere' / 'current'
    here.mkdir(parents=True)
    monkeypatch.chdir(here)
    seen = {}

    def captured(action, payload):
        seen.update(action=action, payload=payload)
        return {'changed': False}
    monkeypatch.setattr(diagnostic_commands, 'bridge_action', captured)
    # The copy itself is not run: what matters here is the request it is given.
    cli(capsys, '--root', str(root), 'science', 'lens-copy', 'custom-lens-abc', '--from', '../first')
    assert seen['action'] == 'lens-copy'
    assert seen['payload']['fromWorkspace'] == f'{here.resolve()}/../first'


# --- a file that is not there, or cannot be read ----------------------------------


def test_a_missing_or_unreadable_file_is_said_in_words(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    (root / 'requests').mkdir(parents=True)
    monkeypatch.chdir(root)
    base = ['--root', str(root), 'science', 'input-plan']
    absolute = str(tmp_path / 'nowhere/request.json')

    def refused(path):
        code, document = cli(capsys, *base, path)
        assert (code, document['state']) == (66, 'notFound'), document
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
        66, 'inputFileNotFound', 'No evidence archive was named: the path given is empty.')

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
    assert (code, document['state'], document['error']['code']) == (66, 'notFound', 'inputFileUnreadable')
    assert document['error']['reason'] == (
        f"The settings file at binary.json (looked for at {root.resolve() / 'binary.json'}) is not UTF-8 text.")


def within(seconds, work):
    """Run ``work`` on another thread and give it ``seconds``. Returns
    ``(finished, value)``: a call that would wait for ever does not take the
    test run with it."""
    box = {}

    def run():
        try:
            box['value'] = work()
        except BaseException as exc:      # the caller looks at it
            box['value'] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive(), box.get('value')


def test_a_pipe_is_refused_without_being_opened(tmp_path, monkeypatch):
    """Opening a named pipe to read it waits for a writer, for ever. Nothing
    that is not a regular file is opened at all."""
    root = tmp_path / 'workspace'
    root.mkdir()
    monkeypatch.chdir(root)
    pipe = root / 'evidence.tar.gz'
    os.mkfifo(pipe)
    said = ('The evidence archive must be a file, and evidence.tar.gz (looked for at '
            f'{root.resolve() / "evidence.tar.gz"}) is a pipe, a socket, or a device.')

    def answer():
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = client_cli.main(['--root', str(root), 'science', 'import', 'evidence.tar.gz',
                                    '--sha256', 'a' * 64, '--json'])
        return code, json.loads(out.getvalue())

    try:
        finished, value = within(20, lambda: science_files.locate('evidence.tar.gz', science_files.ARCHIVE))
        assert finished, 'locate opened the pipe and is waiting for a writer'
        assert isinstance(value, science_files.FileRefusal) and str(value) == said
        assert (value.code, value.repair_action) == ('inputFileUnreadable', science_files.ARCHIVE.repair)
        finished, value = within(20, answer)
        assert finished, 'science import opened the pipe and is waiting for a writer'
        code, document = value
        assert (code, document['state'], document['error']['code']) == (66, 'notFound', 'inputFileUnreadable')
        assert document['error']['reason'] == said
    finally:
        # Let go of a reader that is waiting, so that it does not outlive the test.
        with contextlib.suppress(OSError):
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))


def test_a_cause_the_system_gives_no_words_for_is_said_the_same_on_both_clients():
    wordless = science_files._unreadable('spec.json', science_files.CORPUS_SPEC, '/work/study/spec.json',
                                         OSError('no errno, no words'), False)
    assert str(wordless) == ('The corpus specification at spec.json (looked for at /work/study/spec.json) could not '
                             'be read: the file could not be opened.')
    assert wordless.code == 'inputFileUnreadable' and 'OSError' not in str(wordless)


def test_a_byte_order_mark_is_not_part_of_the_text(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    monkeypatch.chdir(root)
    (root / 'marked.json').write_bytes(b'\xef\xbb\xbf{"marked": true}')
    assert science_files.read_text('marked.json', science_files.CORPUS_SPEC) == '{"marked": true}'
    for arguments in (['corpus-preview', 'marked.json'], ['draft', 'jlens-fit', '--answers', 'marked.json'],
                      ['measurements-review', 'a-study', '--settings', 'marked.json']):
        code, refused = cli(capsys, '--root', str(root), 'science', *arguments)
        # Read and parsed: what is refused is what the file says, not its first three bytes.
        assert code != 0 and 'not valid JSON' not in refused['error']['reason'], (arguments, refused)


def test_a_tilde_follows_home(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    home = tmp_path / 'a-home'
    home.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv('HOME', str(home) + '/')
    assert science_files.absolute('~/request.json') == str(home / 'request.json')
    code, refused = cli(capsys, '--root', str(root), 'science', 'input-plan', '~/request.json')
    assert (code, refused['error']['code']) == (66, 'inputFileNotFound')
    assert refused['error']['reason'] == (
        f"No request file was found at ~/request.json (looked for at {home / 'request.json'}).")


def test_the_bridge_says_a_missing_file_the_same_way(tmp_path, monkeypatch, capsys):
    """What the Mac receives when the file it named is not there: the same
    code and sentence, and the state that makes it a 66. Both command lines
    have located their files before they get here, so this caller has no
    current directory, and is told to give the full path."""
    root = tmp_path / 'workspace'
    root.mkdir()
    missing = str(tmp_path / 'requests/request.json')
    answer = bridge(monkeypatch, capsys, 'input-plan', {'workspaceRoot': str(root), 'requestFile': missing})
    assert (answer['ok'], answer['state'], answer['code']) == (False, 'notFound', 'inputFileNotFound')
    assert answer['reason'] == f'No request file was found at {missing}.'
    assert answer['repairAction'] == science_files.REQUEST.full_path_repair == (
        'Give the full path of the request file: `science publish` prints it as requestFile.')
    archive = str(tmp_path / 'evidence.tar.gz')
    answer = bridge(monkeypatch, capsys, 'import',
                    {'workspaceRoot': str(root), 'archivePath': archive, 'archiveSHA256': 'a' * 64})
    assert (answer['state'], answer['code'], answer['reason']) == (
        'notFound', 'inputFileNotFound', f'No evidence archive was found at {archive}.')
    assert answer['repairAction'] == science_files.ARCHIVE.full_path_repair
    assert 'current directory' not in answer['repairAction']


def test_a_file_that_is_not_json_keeps_its_code_and_gets_its_own_sentence(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'workspace'
    root.mkdir()
    monkeypatch.chdir(root)
    (root / 'broken.json').write_text('{not json')
    expected = 'Expecting property name enclosed in double quotes at line 1, column 2'
    for arguments, noun in ((['input-plan', 'broken.json'], 'request file'),
                            (['draft', 'jlens-fit', '--answers', 'broken.json'], 'answers file'),
                            (['measurements-review', 'a-study', '--settings', 'broken.json'], 'settings file'),
                            (['policy-review', 'broken.json'], 'settings file'),
                            (['policy-attach-review', 'broken.json'], 'settings file'),
                            (['corpus-preview', 'broken.json'], 'corpus specification')):
        code, refused = cli(capsys, '--root', str(root), 'science', *arguments)
        # Refused (65) under the family's code, as before: only the words are new.
        assert (code, refused['state'], refused['error']['code']) == (65, 'refused', 'diagnosticTransportRefused'), arguments
        assert refused['error']['reason'] == f'The {noun} is not valid JSON ({expected}).'
        assert refused['error']['repairAction'] == f'Correct the JSON in the {noun}, then run the command again.'
    # What the strict reader of policy settings also refuses is still its own to say.
    (root / 'twice.json').write_text('{"a": 1, "a": 2}')
    code, refused = cli(capsys, '--root', str(root), 'science', 'policy-review', 'twice.json')
    assert (code, refused['error']['code']) == (65, 'probeArtifactRefused')
    assert refused['error']['reason'] == 'Duplicate JSON key: a.'


def test_a_probe_that_is_not_there_is_said_without_errno(tmp_path, capsys):
    root = tmp_path / 'workspace'
    (root / 'runs/a-run').mkdir(parents=True)
    code, refused = cli(capsys, '--root', str(root), 'science', 'probe-inspect', 'runs/a-run/missing.probe.json')
    assert (code, refused['error']['code']) == (65, 'probeArtifactRefused')
    assert refused['error']['reason'] == (
        'The selected probe library or file could not be read: No such file or directory: '
        f"{root.resolve() / 'runs/a-run/missing.probe.json'}")
    assert 'Errno' not in refused['error']['reason']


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
    # A key is whatever was looked up. One word is said to be a key that was not found, and is not called a
    # record's field; anything else is the text the exception carries.
    assert diagnostic_commands.reason_for(KeyError('path')) == "The key 'path' was not found."
    assert diagnostic_commands.reason_for(KeyError('HOME')) == "The key 'HOME' was not found."
    assert diagnostic_commands.reason_for(KeyError("filename 'x' not found")) == "filename 'x' not found"
    assert diagnostic_commands.reason_for(KeyError(3)) == '3'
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
    assert str(caught.value) == ('science publish needs a nonempty answersText (--answers), destination '
                                 '(--destination), and planSHA256 (--plan-sha256). science publish does not take '
                                 'surprise.')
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


def test_a_field_is_named_by_its_flag_where_the_verb_takes_it_as_a_flag(tmp_path):
    root = str(tmp_path)

    def lacking(action, payload):
        with pytest.raises(archives.MalformedRequest) as caught:
            diagnostic_commands.workspace_action(action, {'workspaceRoot': root, **payload})
        return str(caught.value)

    assert lacking('package', {'requestFile': '/r.json', 'archivePath': '', 'planSHA256': 'abc'}) == (
        'science package needs a nonempty archivePath (--archive).')
    # `science import` takes its archive as the positional, so there it is the field alone.
    assert lacking('import', {'archivePath': '', 'archiveSHA256': ''}) == (
        'science import needs a nonempty archivePath and archiveSHA256 (--sha256).')
    assert lacking('sae-pin-plan', {'path': 'prompts/roster.json', 'experiment': ''}) == (
        'science sae-pin-plan needs a nonempty experiment (--experiment).')
    assert lacking('sae-pin', {'path': 'prompts/roster.json'}) == (
        'science sae-pin needs a nonempty experiment (--experiment) and planSHA256 (--plan-sha256).')
    # The measurement verbs take the study as the positional and the settings as a flag.
    assert lacking('measurements-save', {}) == (
        'science measurements-save needs a nonempty experiment, planSHA256 (--plan-sha256), and settingsText '
        '(--settings).')
    assert lacking('policy-publish', {}) == (
        'science policy-publish needs a nonempty planSHA256 (--plan-sha256) and settingsText.')
    assert lacking('draft', {'operation': 'jlens-fit'}) == 'science draft needs a nonempty answersText (--answers).'
    assert lacking('corpus-publish', {'previewID': 'abc'}) == (
        'science corpus-publish needs a nonempty destination (--destination) and planSHA256 (--plan-sha256).')
    # Every flag named is one the verb declares, and every field a verb takes as a flag is named by it.
    specs = {spec.verb: spec for spec in science_commands.VERB_SPECS}
    for (action, field), flag in diagnostic_commands._ACTION_FIELD_FLAGS.items():
        assert flag in specs[action].value_flags, (action, field)
    for field, flag in diagnostic_commands._FIELD_FLAGS.items():
        assert any(flag in spec.value_flags | spec.boolean_flags | {'--out'} for spec in specs.values()), field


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
        'Give archivePath (--archive) a path where no file exists yet. The existing file was not changed.')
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


class StagingEngine:
    """An engine that has staged whatever it is asked to stage."""

    def __init__(self, staged=None):
        self.staged = staged

    def stage_diagnostic(self, path, digest):
        return {'request': {'inputBundleSHA256': self.staged or digest}}


def stage(monkeypatch, root, digest, engine):
    monkeypatch.setenv('STEERLAB_ROOT', str(root))
    invocation = client_cli.Invocation(
        family='runner', spec=client_cli.spec_for('runner', 'science-stage'),
        positionals=['/staged/request.tar.gz'], flags={'--sha256': [digest], '--runner': ['http://127.0.0.1:9']})
    with pytest.raises(client_cli.ClientRefusal) as caught:
        diagnostic_commands.remote(engine, invocation, {})
    return caught.value


def test_the_local_half_of_staging_is_repaired_in_the_workspace_on_both_clients(tmp_path, monkeypatch, capsys):
    """Once the engine has staged the archive, what is left is a note in this
    workspace. The Mac writes it through the bridge action `staged-request`,
    this client inside `runner science-stage`: the same refusal of it gets
    the same repair, about the workspace. The remote half stays custody."""
    root = tmp_path / 'workspace'
    (root / '.steerlab').mkdir(parents=True)
    (tmp_path / 'elsewhere').mkdir()
    (root / '.steerlab/diagnostic-requests').symlink_to(tmp_path / 'elsewhere', target_is_directory=True)
    digest = 'c' * 64
    refused = stage(monkeypatch, root, digest, StagingEngine())
    assert refused.reason.startswith('Transport and custody refuse symlinks or non-directory ancestors: ')
    assert refused.repair_action == diagnostic_commands.INPUT_PATH_REPAIR
    assert (refused.code, refused.state) == ('diagnosticTransportRefused', 'blocked')      # as before
    answer = bridge(monkeypatch, capsys, 'staged-request', {'workspaceRoot': str(root), 'bundleSHA256': digest})
    assert (answer['reason'], answer['repairAction']) == (refused.reason, refused.repair_action)
    # An engine that staged something else: that is about the archive, and keeps the custody sentence.
    refused = stage(monkeypatch, root, digest, StagingEngine(staged='d' * 64))
    assert refused.reason == 'The stage response differs from the supplied archive digest.'
    assert refused.repair_action == CUSTODY


def test_a_roster_that_does_not_validate_is_refused_as_the_mac_refuses_it(tmp_path, monkeypatch, capsys):
    """The two readers raise classes that are not a `ValueError`. This client
    let them through as a failure (70, `verbFailed`) where the Mac, through
    the bridge, answers a refusal with the verb's repair."""
    root = tmp_path / 'workspace'
    (root / 'prompts').mkdir(parents=True)
    (root / 'prompts/roster.json').write_text('{"schemaVersion": 1, "surprise": true}')
    (root / 'prompts/record.json').write_text('{not json')
    for verb, file, said in (('sae-check', 'prompts/roster.json', 'the candidate manifest has unknown key(s) surprise'),
                             ('sae-show', 'prompts/record.json', 'the qualification record is not valid JSON'),
                             ('sae-show', 'prompts/roster.json', 'the qualification record has unknown key(s) surprise')):
        code, refused = cli(capsys, '--root', str(root), 'science', verb, file)
        assert (code, refused['state'], refused['error']['code']) == (65, 'refused', 'diagnosticTransportRefused'), verb
        assert refused['error']['reason'].startswith(said)
        assert refused['error']['repairAction'] == diagnostic_commands.ACTION_REPAIRS[verb]
        answer = bridge(monkeypatch, capsys, verb, {'workspaceRoot': str(root), 'path': file})
        assert (answer['state'], answer['code'], answer['reason'], answer['repairAction']) == (
            refused['state'], refused['error']['code'], refused['error']['reason'], refused['error']['repairAction'])
    # Only the SAE verbs read a roster: the same class from any other verb is raised as it was.
    from steerlab_server.experiment.sae_candidates import CandidateManifestError

    def raises(*_):
        raise CandidateManifestError('not a roster verb')
    monkeypatch.setattr(diagnostic_commands, 'bridge_action', raises)
    code, failed = cli(capsys, '--root', str(root), 'science', 'custody')
    assert (code, failed['state'], failed['error']['code']) == (70, 'failed', 'verbFailed')

    # And only a roster's own classes: anything else an SAE verb raises is a
    # failure, as it was, and is never dressed as "correct the roster".
    def fails(*_):
        raise RuntimeError('a programming error')
    monkeypatch.setattr(diagnostic_commands, 'bridge_action', fails)
    code, failed = cli(capsys, '--root', str(root), 'science', 'sae-check', 'prompts/roster.json')
    assert (code, failed['state'], failed['error']['code']) == (70, 'failed', 'verbFailed')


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


# --- the engine's workspace route says what the command lines say -----------------


@pytest.fixture
def route(battery, monkeypatch):
    """`POST /api/science/workspace/{action}` on an engine that serves the
    workspace. It runs the local actions both command lines run."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api.diagnostic_transport_routes import build_router
    root, file, elsewhere = battery
    monkeypatch.chdir(elsewhere)          # the engine's own working directory
    app = FastAPI()
    app.include_router(build_router(SimpleNamespace()))
    with TestClient(app) as client:
        def post(action, **fields):
            response = client.post(f'/api/science/workspace/{action}', json={'workspaceRoot': str(root), **fields})
            return response.status_code, response.json()
        yield SimpleNamespace(post=post, root=root, file=file, elsewhere=elsewhere)


def refused(answer):
    status, body = answer
    assert status == 409, body            # every refusal on this route, as before
    detail = body['detail']
    assert set(detail) == {'code', 'reason', 'repairAction'}
    return detail['code'], detail['reason'], detail['repairAction']


def test_the_workspace_route_answers_a_file_that_is_not_there(route):
    missing = str(route.root / 'requests/none.json')
    assert refused(route.post('input-plan', requestFile=missing)) == (
        'inputFileNotFound', f'No request file was found at {missing}.',
        'Give the full path of the request file: `science publish` prints it as requestFile.')
    # A relative path is still read from the engine's working directory, as it was. The reason says where
    # that is, and the repair does not send the caller to a current directory it does not have.
    assert refused(route.post('input-plan', requestFile='requests/none.json')) == (
        'inputFileNotFound',
        f"No request file was found at requests/none.json (looked for at {route.elsewhere / 'requests/none.json'}).",
        science_files.REQUEST.full_path_repair)
    archive = str(route.root / 'evidence.tar.gz')
    assert refused(route.post('import', archivePath=archive, archiveSHA256='a' * 64)) == (
        'inputFileNotFound', f'No evidence archive was found at {archive}.',
        'Give the full path of the evidence archive (.tar.gz) on this machine.')


def test_the_workspace_route_keeps_reading_a_relative_path_from_its_working_directory(route):
    (route.elsewhere / 'request.json').write_text(route.file.read_text())
    status, plan = route.post('input-plan', requestFile='request.json')
    assert status == 200 and len(plan['planSHA256']) == 64


def test_the_workspace_route_chooses_the_repair_by_the_action(route):
    broken = route.root / 'broken.json'
    broken.write_text('{not json')
    assert refused(route.post('input-plan', requestFile=str(broken))) == (
        'diagnosticTransportRefused',
        'The request file is not valid JSON (Expecting property name enclosed in double quotes at line 1, column 2).',
        'Correct the JSON in the request file, then run the command again.')

    with pytest.raises(method_authoring.AuthoringRefusal) as unknown:
        method_authoring.interview('no-such-operation')
    assert refused(route.post('interview', operation='no-such-operation')) == (
        'diagnosticTransportRefused', 'Choose a method with a shipped authoring interview.',
        unknown.value.repair_action)
    assert unknown.value.repair_action.startswith('Name one of the operations that has an interview: optvec-train, ')

    assert refused(route.post('staged-request', bundleSHA256='not-a-digest')) == (
        'diagnosticTransportRefused', 'Use the inputBundleSHA256 returned by staging.',
        'Stage the archive with science-stage and give the inputBundleSHA256 it returns: 64 lowercase '
        'hexadecimal characters.')

    status, plan = route.post('input-plan', requestFile=str(route.file))
    assert status == 200
    taken = route.root / 'taken.tar.gz'
    taken.write_text('already here')
    assert refused(route.post('package', requestFile=str(route.file), archivePath=str(taken),
                              planSHA256=plan['planSHA256'])) == (
        'diagnosticTransportRefused', 'Archive destination already exists; choose a new file.',
        'Give archivePath (--archive) a path where no file exists yet. The existing file was not changed.')
    assert taken.read_text() == 'already here'

    # A refusal that names no repair of its own gets the verb's, where it used to get the custody sentence.
    (route.root / 'prompts/batteries/example.jsonl').unlink()
    assert refused(route.post('input-plan', requestFile=str(route.file))) == (
        'diagnosticTransportRefused', 'Required input or output is missing: prompts/batteries/example.jsonl',
        diagnostic_commands.INPUT_PATH_REPAIR)
    code, reason, repair = refused(route.post('draft', operation='optvec-geometry', answersText='{}'))
    assert code == 'diagnosticTransportRefused' and reason.startswith('Supply the complete interview answer document')
    assert repair == diagnostic_commands.ACTION_REPAIRS['draft']
    # A usage error names what is missing.
    assert refused(route.post('package', requestFile=str(route.file), archivePath=str(taken), planSHA256='')) == (
        'usage', 'science package needs a nonempty planSHA256 (--plan-sha256).',
        'Run `science input-plan <request.json>`, review what it shows, and pass its planSHA256 as --plan-sha256. '
        '`science package --help` shows everything the command takes.')


def test_the_workspace_route_keeps_the_custody_sentence_on_custody(route):
    archive = route.root / 'evidence.tar.gz'
    archive.write_bytes(b'not an archive')
    assert refused(route.post('import', archivePath=str(archive), archiveSHA256='a' * 64)) == (
        'diagnosticTransportRefused', 'Archive SHA-256 mismatch; nothing is imported.', CUSTODY)
    code, _, repair = refused(route.post('verify-custody', receiptSHA256='b' * 64))
    assert (code, repair) == ('diagnosticTransportRefused', CUSTODY)


def test_the_workspace_route_says_which_workspace_it_serves(route):
    from fastapi.testclient import TestClient  # noqa: F401  (the fixture's client is used)
    status, body = route.post('custody', workspaceRoot=str(route.elsewhere))
    assert status == 409 and body['detail'] == {
        'code': 'diagnosticTransportRefused', 'reason': 'This workbench is serving another workspace.',
        'repairAction': 'Give workspaceRoot as the workspace folder this engine serves, or send the request to the '
                        'engine that serves that workspace.'}


def test_the_workspace_route_refuses_a_roster_that_does_not_validate(route):
    """The roster reader and the qualification-record reader raise classes
    that are not a `ValueError`. The route answered 500 for them: a server
    error, for a document a person can correct. It answers what both command
    lines answer."""
    prompts = route.root / 'prompts'
    prompts.mkdir(parents=True, exist_ok=True)
    (prompts / 'roster.json').write_text('{"schemaVersion": 1, "surprise": true}')
    (prompts / 'record.json').write_text('{not json')
    for action, file, said in (('sae-check', 'prompts/roster.json', 'the candidate manifest has unknown key(s) surprise'),
                               ('sae-show', 'prompts/record.json', 'the qualification record is not valid JSON')):
        code, reason, repair = refused(route.post(action, path=file))
        assert code == 'diagnosticTransportRefused', action
        assert reason.startswith(said), reason
        assert repair == diagnostic_commands.ACTION_REPAIRS[action]


def test_the_workspace_route_still_fails_for_what_is_not_a_refusal(route, monkeypatch):
    """Only the SAE actions read a roster. The same class from any other
    action, and any other exception, is the server error it was."""
    from steerlab_server.experiment.sae_candidates import CandidateManifestError

    def raises(*_):
        raise CandidateManifestError('not a roster action')
    monkeypatch.setattr(diagnostic_commands, 'workspace_action', raises)
    with pytest.raises(CandidateManifestError):
        route.post('custody')

    # Any other exception from an SAE action is the server error it was, too:
    # the handler answers a roster's own classes and nothing else.
    def fails(*_):
        raise RuntimeError('a programming error')
    monkeypatch.setattr(diagnostic_commands, 'workspace_action', fails)
    for action in ('sae-check', 'sae-show', 'sae-pin-plan', 'sae-pin'):
        with pytest.raises(RuntimeError):
            route.post(action, path='prompts/roster.json')


def test_no_other_route_of_the_engine_uses_the_chooser():
    """The stage, export, cleanup, campaign, and fitting-round routes are the
    engine's own. They send what they sent: the exception's repair, or the
    archive family's sentence."""
    import inspect
    from steerlab_server.api import diagnostic_transport_routes
    source = inspect.getsource(diagnostic_transport_routes)
    assert source.count('repair_for(') == 1 and source.count('reason_for(') == 1
    assert source.count("getattr(exc, 'repair_action', archives.Refusal.repair_action)") == 2
