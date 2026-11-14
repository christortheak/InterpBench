"""A file a ``science`` verb is given by its path, and what both clients say
when it is not there, cannot be read, or the command line is incomplete. No
model or GPU imports.

A path typed on a command line is read from the caller's current directory
unless it is absolute. The Python client runs in that directory, so it always
did. The Mac command line hands its work to this client in a scratch directory
of its own, so it makes each such path absolute first (``ScienceFiles.swift``),
and this module is where both find out, in the same words, that nothing is
there.

Only a command line has a current directory. The same files are also named by
callers that have none (the Mac app and its local web service, through the
bridge, and the engine's workspace route), and what they are told is to give
the file's full path (``Role.full_path_repair``).

Every sentence both clients say is here. The Swift twins are in
``ScienceFiles.swift``, and the two are held to the same bytes by
``prompts/fixtures/science-files/refusals.json``.

Paths that are read from the WORKSPACE (a probe, a policy, a roster, a report,
a publication destination) are not this module's: their owners resolve them
against the workspace folder, and no working directory takes part.
"""
from __future__ import annotations

import json
import os
import stat
from typing import NamedTuple

from ..experiment import diagnostic_archives as archives

#: No file is at the path that was given.
NOT_FOUND_CODE = 'inputFileNotFound'
#: Something is there, and it cannot be read as the file that was asked for:
#: a folder, a pipe or a device, a file this user may not read, or bytes that
#: are not text.
UNREADABLE_CODE = 'inputFileUnreadable'
#: Both are the envelope's ``notFound`` (66): the project's convention is
#: that a missing file is ``notFound`` and a bad name or flag value is
#: ``usage`` (64). Swift twin: ``DiagnosticWorkspace.Refusal.notFound``.
STATE = 'notFound'

#: Ends every repair that asks a command line for a path. Swift twin
#: ``ScienceFiles.pathRule``.
PATH_RULE = 'A relative path is read from the current directory.'
#: What a file's cause reads when the operating system gives no words. Swift
#: twin ``ScienceFiles.unknownCause``.
UNKNOWN_CAUSE = 'the file could not be opened'


class Role(NamedTuple):
    """What a file is to the verb that reads it: the noun a sentence uses, and
    what to give, said after "Give the path" or "Give the full path". Swift
    twin ``ScienceFiles.Role``."""

    noun: str
    what: str

    @property
    def repair(self):
        """For a command line, which has a current directory."""
        return 'Give the path ' + self.what + ' ' + PATH_RULE

    @property
    def full_path_repair(self):
        """For a caller that has none: the app, a web service, an engine's
        route."""
        return 'Give the full path ' + self.what


#: ``science input-plan`` and ``science package``.
REQUEST = Role('request file', 'of the request file: `science publish` prints it as requestFile.')
#: ``science import``.
ARCHIVE = Role('evidence archive', 'of the evidence archive (.tar.gz) on this machine.')
#: The policy verbs' settings, and ``--settings``.
SETTINGS = Role('settings file', 'of the settings file (JSON).')
#: ``science corpus-preview``.
CORPUS_SPEC = Role('corpus specification', 'of the corpus specification (JSON).')
#: ``--answers``.
ANSWERS = Role('answers file',
               'of the answers file (JSON): `science interview <operation>` shows the questions and fields '
               'it answers.')
#: ``runner science-plan`` and ``runner science-submit``: the request file a
#: publication printed, or the note of a staged request.
RUNNER_REQUEST = Role('request file',
                      'of the request file: `science publish` prints it as requestFile, and `runner '
                      'science-stage` prints the note of a staged request as localRequestPath.')
#: ``science-call --request``.
ACTION_REQUEST = Role('request document',
                      'of the request document (JSON) for this action: `science operation <operation>` '
                      'shows what each action takes.')


class FileRefusal(archives.Refusal):
    """A file named for a verb to read that is not there, or is there and
    cannot be read. ``notFound`` (66): nothing ran, and the repair says what
    to give."""

    state = STATE

    def __init__(self, message, repair_action, code):
        super().__init__(message)
        self.repair_action = repair_action
        self.code = code


class NotJSON(archives.Refusal):
    """A file that was read and is not JSON. Refused (65) under the family's
    code, as it always was; the sentence and the repair are its own."""

    def __init__(self, message, repair_action):
        super().__init__(message)
        self.repair_action = repair_action


# --- where a typed path is looked for ------------------------------------------


def absolute(typed, directory=None):
    """Where a path typed on the command line is looked for. After ``~``
    (which follows ``HOME`` when it is set), an absolute path is used exactly
    as it was typed. A relative one is ``directory``, the caller's current
    directory, joined to what was typed, with ``.`` segments and repeated
    slashes dropped from the typed part.

    ``..`` is never folded: through a symbolic link, ``link/../file`` is the
    file beside the folder the link points at, and only the operating system
    knows which that is. Swift twin ``ScienceFiles.absolute``, by the same
    rule byte for byte."""
    named = os.path.expanduser(str(typed))
    if named.startswith('/'):
        return named
    kept = [part for part in named.split('/') if part not in ('', '.')]
    base = str(directory or os.getcwd()).rstrip('/')
    return base + '/' + '/'.join(kept) if kept else base or '/'


def _where(typed, absolute_path):
    """How a sentence names a path: as it was typed, and where that was looked
    for when the two differ."""
    typed = str(typed)
    return absolute_path if typed == absolute_path else f'{typed} (looked for at {absolute_path})'


# --- the sentences both clients say -------------------------------------------


def empty_reason(noun):
    """Swift twin ``ScienceFiles.emptyReason``."""
    return f'No {noun} was named: the path given is empty.'


def not_found_reason(noun, typed, absolute_path):
    """Swift twin ``ScienceFiles.notFoundReason``."""
    return f'No {noun} was found at {_where(typed, absolute_path)}.'


def folder_reason(noun, typed, absolute_path):
    """Swift twin ``ScienceFiles.folderReason``."""
    return f'The {noun} must be a file, and {_where(typed, absolute_path)} is a folder.'


def not_regular_reason(noun, typed, absolute_path):
    """Swift twin ``ScienceFiles.notRegularReason``."""
    return f'The {noun} must be a file, and {_where(typed, absolute_path)} is a pipe, a socket, or a device.'


def unreadable_reason(noun, typed, absolute_path, cause):
    """``cause`` is the operating system's own words, such as "Permission
    denied". Swift twin ``ScienceFiles.unreadableReason``."""
    return f'The {noun} at {_where(typed, absolute_path)} could not be read: {cause}.'


def not_text_reason(noun, typed, absolute_path):
    """Swift twin ``ScienceFiles.notTextReason``."""
    return f'The {noun} at {_where(typed, absolute_path)} is not UTF-8 text.'


def not_json_reason(noun, detail):
    return f'The {noun} is not valid JSON ({detail}).'


def not_json_repair(noun):
    return f'Correct the JSON in the {noun}, then run the command again.'


# --- reading ---------------------------------------------------------------------


def _repair(role, full_path):
    return role.full_path_repair if full_path else role.repair


def _unreadable(typed, role, path, exc, full_path):
    cause = exc.strerror or UNKNOWN_CAUSE
    return FileRefusal(unreadable_reason(role.noun, typed, path, cause), _repair(role, full_path), UNREADABLE_CODE)


def locate(typed, role, directory=None, *, full_path=False):
    """The absolute path of a regular file that is there and can be opened,
    or the refusal that says where it was looked for. ``full_path`` is for a
    caller that has no current directory: the repair then asks for the full
    path. Swift twin ``ScienceFiles.locate``."""
    repair = _repair(role, full_path)
    if not str(typed):
        raise FileRefusal(empty_reason(role.noun), repair, NOT_FOUND_CODE)
    path = absolute(typed, directory)
    try:
        mode = os.stat(path).st_mode          # follows symbolic links
    except (OSError, ValueError):
        raise FileRefusal(not_found_reason(role.noun, typed, path), repair, NOT_FOUND_CODE) from None
    if stat.S_ISDIR(mode):
        raise FileRefusal(folder_reason(role.noun, typed, path), repair, UNREADABLE_CODE)
    if not stat.S_ISREG(mode):
        # Before anything is opened: opening a named pipe waits for a writer.
        raise FileRefusal(not_regular_reason(role.noun, typed, path), repair, UNREADABLE_CODE)
    try:
        # Opened and closed, nothing read: a file this user may not read is
        # said here, while the path as it was typed is still known.
        open(path, 'rb').close()
    except OSError as exc:
        raise _unreadable(typed, role, path, exc, full_path) from exc
    return path


def read_bytes(typed, role, directory=None, *, full_path=False):
    path = locate(typed, role, directory, full_path=full_path)
    try:
        with open(path, 'rb') as handle:
            return handle.read()
    except OSError as exc:
        raise _unreadable(typed, role, path, exc, full_path) from exc


def read_text(typed, role, directory=None, *, full_path=False):
    """The file's text, read as UTF-8 on both clients. A byte-order mark at
    the start is not part of the text, on both."""
    data = read_bytes(typed, role, directory, full_path=full_path)
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise FileRefusal(not_text_reason(role.noun, typed, absolute(typed, directory)),
                          _repair(role, full_path), UNREADABLE_CODE) from exc


def loads(data, role):
    """``json.loads``, with a failure said in words: which file, and where in
    it the JSON stops being JSON."""
    try:
        return json.loads(data)
    except ValueError as exc:
        detail = (f'{exc.msg} at line {exc.lineno}, column {exc.colno}' if isinstance(exc, json.JSONDecodeError)
                  else 'its bytes are not text a JSON reader can decode')
        raise NotJSON(not_json_reason(role.noun, detail), not_json_repair(role.noun)) from exc


# --- a command line that is incomplete ------------------------------------------

#: The review each ``--plan-sha256`` comes from: what to run to get the hash a
#: verb was not given. Swift twin ``ScienceFiles.planSources``.
PLAN_SOURCES = {
    'policy-publish': 'science policy-review <settings.json>',
    'policy-attach': 'science policy-attach-review <settings.json>',
    'measurements-save': 'science measurements-review <experiment> --settings <settings.json>',
    'corpus-publish': 'science corpus-preview <spec.json>',
    'artifact-import': 'science artifact-plan <description.json>',
    'sae-pin': 'science sae-pin-plan <roster-path> --experiment <experiment>',
    'publish': 'science draft <operation> --answers <answers.json>',
    'package': 'science input-plan <request.json>',
}
PLAN_FLAG = '--plan-sha256'


def listed(items):
    """``a``, ``a and b``, or ``a, b, and c``. Swift twin ``ScienceFiles.listed``."""
    items = list(items)
    if len(items) <= 2:
        return ' and '.join(items)
    return ', '.join(items[:-1]) + ', and ' + items[-1]


def _given(count):
    return 'none was given' if count == 0 else '1 was given' if count == 1 else f'{count} were given'


def usage_reason(command, positional, given, missing=(), repeated=()):
    """What a command line lacks, by name. ``command`` is the family and verb
    (``science package``), ``positional`` the verb's declared positional
    (``<request.json>``, or empty when it takes none), ``given`` how many
    positional arguments were typed. Swift twin ``ScienceFiles.usageReason``."""
    sentences = []
    if positional and given != 1:
        sentences.append(f'{command} takes one {positional}, and {_given(given)}.')
    elif not positional and given:
        sentences.append(f'{command} takes no positional argument, and {_given(given)}.')
    if missing:
        sentences.append(f'{command} needs {listed(sorted(missing))}.')
    for flag in sorted(repeated):
        sentences.append(f'{flag} was given more than once.')
    return ' '.join(sentences) or f'{command} was not given what it takes.'


def plan_source(verb):
    """How to get the plan hash ``verb`` needs, or None when it takes none."""
    source = PLAN_SOURCES.get(verb)
    return (f'Run `{source}`, review what it shows, and pass its planSHA256 as {PLAN_FLAG}.'
            if source else None)


def usage_repair(command, verb=None, plan_missing=False):
    """How to complete the command line: where a missing plan hash comes
    from, then where the verb's whole surface is shown. Swift twin
    ``ScienceFiles.usageRepair``."""
    lead = plan_source(verb) if plan_missing else None
    return (lead + ' ' if lead else '') + f'`{command} --help` shows everything the command takes.'


def usage(command, positional, given, missing=(), repeated=(), verb=None):
    """The refusal for an incomplete command line."""
    refusal = archives.MalformedRequest(usage_reason(command, positional, given, missing, repeated))
    refusal.repair_action = usage_repair(command, verb, PLAN_FLAG in missing)
    return refusal
