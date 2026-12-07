#!/usr/bin/env python3
"""Prove managed adapters leave the existing scientific owners' ASTs unchanged."""
import argparse
import ast
import hashlib
import io
from pathlib import Path
import subprocess
import tokenize

ROOT = Path(__file__).resolve().parents[2]
OWNER_MODULES = (
    'optvec_train', 'optvec_eval', 'optvec_geometry', 'optvec_interpret',
    'optvec_gradient', 'optvec_jspace', 'optvec_campaign', 'family_report',
    'sae_qualification', 'sae_candidates', 'analysis_workflow',
)
LENS_IMPORT = 'from . import artifact_paths\n'
OLD_CALL = 'paths.resolve(record.converted.path, root)'
NEW_CALL = 'artifact_paths.converted_file(record.lensID, record.converted.path, root)'


#: Reviewed additions to analysis_workflow, each removed (or reverted) exactly
#: once before the AST comparison; anything else in the module must match the
#: base. P6 adds one independent descriptive report. Waves 2 and 3 (reviewed,
#: approved 2026-10-05) add outcome-coverage.json: the outcomes that reached
#: the effect rows and those the run could not produce, computed read-only from
#: the records and the finished rows; and the exclusion-pin refusal's repair
#: text is now spelled for the client that shows it. On 2026-10-12 (reviewed,
#: approved) each pooled effect row records its unit, "item" or "transcript",
#: in the column stratified rows already filled, so no reader has to infer it.
#: No existing endpoint or statistic body changes. On 2026-10-17 (reviewed,
#: approved) an opt-in `reread_choices`, off by default, re-reads stored
#: choices with the current parser in memory and stamps choice-reread.json;
#: without it the analysis is unchanged. On 2026-10-22 (reviewed, approved)
#: the epoch guard's call carries `--reread-choices` into its refusal's repair,
#: so following the repair re-reads too; no statistic or input changes. On
#: 2026-10-25 (reviewed, approved) the source run is chosen and read through
#: source_snapshot: the default is the newest COMPLETED run (an unfinished one
#: only when none has completed, with a warning), the records are parsed from
#: the same bytes exactly as before, and source-snapshot.json records the
#: source's status, record count, and the SHA-256 of those bytes, so a reader
#: can tell a checkpoint's analysis from the finished run's. No statistic,
#: endpoint, or record changes.
ANALYSIS_WORKFLOW_CHANGES = (
    ("""            row.modality = modalities.get(condition, "")
            # What one difference is, recorded rather than left for readers.
            row.unit = "transcript" if clustered else "item"
            rows.append(row)""",
     """            row.modality = modalities.get(condition, "")
            rows.append(row)"""),
    ("""    from . import instrumentation_evidence
    if any('probeMeasurements' in r or 'interventionDecisions' in r for r in records):
        with open(os.path.join(out, 'instrumentation-summary.json'), 'w', encoding='utf-8') as handle:
            json.dump(instrumentation_evidence.summarize(records), handle, indent=2, sort_keys=True, allow_nan=False)

""", ''),
    ("""from .analysis_endpoints import (MARKER_DENSITY_NOT_RECORDED,
    condition_modalities, endpoint_values, key_records_by_transcript,
    marker_density_concepts, marker_density_not_recorded, outcome_coverage,
    promotion_decisions, stratified_effect_rows, transcript_level_diffs)
""", """from .analysis_endpoints import (condition_modalities, endpoint_values,
    key_records_by_transcript, promotion_decisions, stratified_effect_rows,
    transcript_level_diffs)
"""),
    ("""    otherwise derive), the outcome list with each outcome's definition in
    words and anything this engine could not produce (outcome-coverage.json),
    and the promoted-movers funnel artifact for
""", """    otherwise derive), and the promoted-movers funnel artifact for
"""),
    ("""    concepts_without_marker_density = marker_density_not_recorded(
        records, [concept.name for concept in manifest.concepts])
""", ''),
    ("repair=exclusions_mod.pin_required_repair())",
     "repair=exclusions_mod.PIN_REQUIRED_REPAIR)"),
    ("""    coverage = outcome_coverage(
        [row.endpoint for row in rows + stratified_rows],
        marker_concepts=marker_density_concepts(records),
        not_available=[(f"{concept}MarkerDensity", "markerDensity",
                        MARKER_DENSITY_NOT_RECORDED)
                       for concept in concepts_without_marker_density])
    with open(os.path.join(out, "outcome-coverage.json"), "w",
              encoding="utf-8") as handle:
        json.dump(coverage, handle, indent=2, sort_keys=True)
    for entry in coverage["outcomes"]:
        if entry["status"] == "notAvailable":
            _log(f"{entry['name']}: {entry['reason']}")
""", ''),
    ("from . import (choice_deltas, choice_reread, judicial, lifecycle_gates, paths,\n               source_snapshot, turn_endpoint)\n",
     "from . import choice_deltas, judicial, lifecycle_gates, paths, turn_endpoint\n"),
    ("    run_dir = source_snapshot.choose_source(name, root, source_run, log=_log)\n",
     "    run_dir = source_run or latest_run(name, root)\n"),
    ("    records, snapshot_stamp = source_snapshot.read_generations(run_dir)\n",
     """    records = []
    with open(os.path.join(run_dir, "generations.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
"""),
    ("    source_snapshot.write(out, snapshot_stamp)\n", ''),
    ("            adjudicated_endpoint: str | None = None,\n            reread_choices: bool = False) -> str:",
     "            adjudicated_endpoint: str | None = None) -> str:"),
    ("""    # Opt-in choice re-read (--reread-choices): every stored parsedChoice is
    # read again from its stored reply, in memory, before any exclusion or
    # endpoint reads it; stamped in choice-reread.json (see choice_reread).
    choice_reread_stamp = None
    if reread_choices:
        records, choice_reread_stamp = choice_reread.for_analysis(
            run_dir, records, root, study=name, log=_log)
""",
     ''),
    ("    if choice_reread_stamp is not None:\n        choice_reread.write_stamp(out, choice_reread_stamp)\n",
     ''),
    ("        allow_unverified_epoch=allow_unverified_epoch,\n"
     "        repair_flags=(\"--reread-choices\",) if reread_choices else ())",
     "        allow_unverified_epoch=allow_unverified_epoch)"),
)

#: Reviewed wording changes in other owners (approved by the maintainer,
#: 2026-10-23): researcher-facing text states facts instead of citability
#: verdicts ("citable", "not citable evidence"). Each is removed exactly once
#: before the AST comparison, and the whole module must ALSO differ from the
#: base only in string literals (check_wording_only), so no statement, value,
#: name, or control flow can change under this exception.
OWNER_WORDING_CHANGES = {
    'optvec_eval': (
        ("""                        "config. eval.json screens the vector on the test "
                        "split; a confirm-style behavioral study with this "
                        "vector attached as a pinned artifact measures the "
                        "behavior in a frozen study.",""",
         """                        "config. eval.json is screen-grade evidence — citable "
                        "numbers come from a confirm-style behavioral study "
                        "with this vector attached as a pinned artifact.","""),
    ),
    'optvec_jspace': (
        ("""                       "exploratory analysis: the lens's numerics are not "
                       "verified on this runtime")""",
         """                       "exploratory analysis, not citable evidence")"""),
    ),
    'sae_qualification': (
        ('roster records the outcome with no qualification evidence behind it; ',
         'roster records the outcome with no citable evidence behind it; '),
    ),
    'sae_candidates': (
        ('labels are regenerated, so the snapshot is the only stable ',
         'labels are regenerated, so the snapshot is the only citable '),
    ),
}


def tree(source):
    return ast.dump(ast.parse(source), include_attributes=False)


#: The record reading analysis_workflow delegates to since 2026-10-25
#: (reviewed, approved): source_snapshot parses the source's records and
#: stamps the bytes it parsed. It has no base revision to compare against, so
#: the functions that decide which run is read and which of its records are
#: parsed are pinned by their source text, with the docstring,
#: comments, and whitespace normalized away (text rather than ast.dump, whose
#: output differs between Python versions): a change to which records an
#: analysis reads trips this audit, and a reviewed change updates the digest.
#: On 2026-12-07 (reviewed; the new digest for latest_completed_run approved)
#: latest_completed_run finds and orders a study's runs through one rule that
#: the fallback and the results export use too: a run folder numbered within
#: its millisecond (-run-2, -run-10) is admitted, the number is compared as a
#: number, and a folder whose own files name another study is not read. The
#: rule's four functions hold the folder matching and the ordering that
#: latest_completed_run's own body held before, so they are pinned beside it,
#: and so are the names that say which folders are runs
#: (SOURCE_SNAPSHOT_CONSTANTS): the literal "-exp-<name>-run" stood inside
#: the pinned body, and a function's digest does not see a module constant.
#: Additions, so that this audit covers what it covered before. Also on
#: 2026-12-07 (reviewed; the new digest for run_order approved) the stamp is
#: compared as its time, whichever engine spelled it (stamp_time, pinned
#: with the rest), so runs made by both engines stand in the order they
#: were made in. The rule
#: picks which run folder is read and does no arithmetic on a record; status,
#: the record parsing, and choose_source are unchanged.
SOURCE_SNAPSHOT_PINNED = {
    # Which records of the source are parsed, and the stamp of those bytes.
    '_parse': '40492f431001ffb64e31f4f2533d5afd7125b527f6466b4d7bc9cd8db8317e50',
    'read_generations': '858ac1be46ff16baebd176418d8faf52c196a810fe85e0bf1f3cc45276f4c289',
    # Which run is read: its status, the newest completed run, the choice.
    'status': 'cfb10a9d3488db900c0e7597c07c70673331be4ddff25128fafaccf7f59b6a04',
    'latest_completed_run': '0c02623546324685615def1f7204ded165d1a6a235bd45b39511b83540b5ac5f',
    'choose_source': 'ca54d5672f5b0bcedf9ebc515ca1ce883029bde42745cb715a7e90dc1cd4030b',
    # Which folders are a study's runs, and which of them is newest.
    'stamp_time': 'd649e655cac2d7ccb225c28d119489d7a62591a95fbf5b8f7c8a04612209ea90',
    'run_order': '089e7d4b6453bc25d3a1b1051ceb0cbafbd791ca5160ca81405d9e3d07680b18',
    'newest_first': '7eed10aab7f7b3405249263a31906e42135db98825190fb7eb3e0946f19f0788',
    'run_study': 'a6e029a4caed77dbee615ead33d3587399118c96df1cadf2ebbae37ce3ea67cb',
    'study_runs': 'b43b74be50876f175031ba650c8478f15e5de67e411000c8ea01f9c5a216f2c9',
}


def function_digest(source, name):
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    segment = ast.get_source_segment(source, node)
    first = node.body[0]
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        segment = segment.replace(ast.get_source_segment(source, first), '', 1)
    lines = segment.splitlines(keepends=True)
    comments = [token for token in tokenize.generate_tokens(io.StringIO(segment).readline)
                if token.type == tokenize.COMMENT]
    for token in reversed(comments):
        (row, start), (_, end) = token.start, token.end
        lines[row - 1] = lines[row - 1][:start] + lines[row - 1][end:]
    text = ' '.join(''.join(lines).split())
    return hashlib.sha256(text.encode()).hexdigest()


#: The module constants the run rule reads, each with the source text of its
#: value: which last part of a folder's name makes it a run, and which kinds
#: an analysis and an export admit when no run is named.
SOURCE_SNAPSHOT_CONSTANTS = {
    'ORDINARY_RUN': '"run"',
    'MAC_PANEL_RUN': '"multi-agent-run"',
    'RUN_KINDS_ANALYZED': '(ORDINARY_RUN,)',
    'RUN_KINDS_EXPORTED': '(ORDINARY_RUN, MAC_PANEL_RUN)',
}


def constant_sources(source, name):
    """The source text of every module-level value assigned to ``name``."""
    found = []
    for node in ast.parse(source).body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign))
                   else [])
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            found.append(ast.get_source_segment(source, node.value) if node.value else None)
    return found


def check_source_snapshot(source):
    for name, expected in SOURCE_SNAPSHOT_PINNED.items():
        assert function_digest(source, name) == expected, (
            f'source_snapshot.{name} changed: it decides which records an analysis reads')
    for name, expected in SOURCE_SNAPSHOT_CONSTANTS.items():
        assert constant_sources(source, name) == [expected], (
            f'source_snapshot.{name} changed: it decides which folders are a study\'s runs')


def literals_blanked(source):
    """The module's AST with every string literal emptied: equal for two
    sources exactly when they differ only in string text."""
    parsed = ast.parse(source)
    for node in ast.walk(parsed):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = ''
    return ast.dump(parsed, include_attributes=False)


def check_wording_only(name, before, after):
    """A declared wording change: the declared pairs revert to the base, and
    nothing but string literals differs anywhere in the module."""
    changes = OWNER_WORDING_CHANGES[name]
    for new, _ in changes:
        assert after.count(new) == 1, f'Declared {name} wording change missing or altered: ' + new.strip().splitlines()[0]
    assert literals_blanked(after) == literals_blanked(before), name + ' changed more than string literals'
    assert tree(without_declared_changes(after, changes)) == tree(before), name + ' changed scientific AST'


def without_declared_changes(after, changes):
    """Remove each declared change exactly once; refuse when one is missing or altered."""
    for new, old in changes:
        assert after.count(new) == 1, 'Declared analysis_workflow change missing or altered: ' + new.strip().splitlines()[0]
        after = after.replace(new, old)
    return after


def check_analysis_workflow(before, after):
    assert tree(before) == tree(without_declared_changes(after, ANALYSIS_WORKFLOW_CHANGES)), \
        'analysis_workflow changed scientific AST'


def check_lens(before, after):
    """Require the intended substitutions and permit only those changes."""
    count = before.count(OLD_CALL)
    assert count > 0, 'Baseline has no declared resolver call'
    assert after.count(LENS_IMPORT) == 1, 'Expected one artifact_paths import'
    assert after.count(NEW_CALL) == count, 'Expected every declared resolver substitution'
    assert OLD_CALL not in after, 'An original resolver call remains'
    normalized = after.replace(LENS_IMPORT, '').replace(NEW_CALL, OLD_CALL)
    assert tree(normalized) == tree(before), 'Changes beyond the declared resolver substitution/import'


def must_refuse(before, changed, label):
    try:
        check_lens(before, changed)
    except AssertionError:
        return
    raise AssertionError('Negative control was accepted: ' + label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='6a94a8f')
    args = parser.parse_args()

    def read(name, family):
        path = f'Server/steerlab_server/{family}/{name}.py'
        before = subprocess.check_output(['git', 'show', args.base + ':' + path], cwd=ROOT, text=True)
        return before, (ROOT / path).read_text()

    for name in OWNER_MODULES:
        before, after = read(name, 'experiment')
        if name == 'analysis_workflow':
            check_analysis_workflow(before, after)
            # Mutation controls through the SAME gate: an altered declared
            # change, and a changed existing statistic body, are both refused.
            for label, mutant in (
                    ('altered coverage rows', after.replace('rows + stratified_rows]', 'rows]', 1)),
                    ('altered unit stamp', after.replace('"transcript" if clustered else "item"', '"item"', 1)),
                    ('re-read on by default', after.replace('reread_choices: bool = False', 'reread_choices: bool = True', 1)),
                    ('re-read without its gate', after.replace('    if reread_choices:\n        records, choice_reread_stamp', '    if True:\n        records, choice_reread_stamp', 1)),
                    ('removed repair change', after.replace('pin_required_repair()', 'PIN_REQUIRED_REPAIR', 1)),
                    ('snapshot stamp not written', after.replace('    source_snapshot.write(out, snapshot_stamp)\n', '', 1)),
                    ('source chosen without its admission', after.replace('source_snapshot.choose_source(name, root, source_run, log=_log)', 'source_run or latest_run(name, root)', 1)),
                    ('changed existing body', after.replace('    stratified_rows: list = []', '    stratified_rows: list = [None]', 1))):
                assert mutant != after, 'Mutation control did not apply: ' + label
                try:
                    check_analysis_workflow(before, mutant)
                except AssertionError:
                    continue
                raise AssertionError('Negative control was accepted: ' + label)
            after = without_declared_changes(after, ANALYSIS_WORKFLOW_CHANGES)
        elif name in OWNER_WORDING_CHANGES:
            check_wording_only(name, before, after)
            # Mutation controls through the SAME gate: a declared change that
            # is missing, and a change beyond string text, are both refused.
            new, old = OWNER_WORDING_CHANGES[name][0]
            for label, mutant in (
                    ('missing wording change', after.replace(new, old, 1)),
                    ('non-literal change', after + '\nAUDIT_NEGATIVE_CONTROL = True\n')):
                assert mutant != after, 'Mutation control did not apply: ' + label
                try:
                    check_wording_only(name, before, mutant)
                except AssertionError:
                    continue
                raise AssertionError('Negative control was accepted: ' + label + ' in ' + name)
            after = without_declared_changes(after, OWNER_WORDING_CHANGES[name])
        assert tree(before) == tree(after), name + ' changed scientific AST'
        assert tree(after + '\nAUDIT_NEGATIVE_CONTROL = True\n') != tree(before)
    print(f'{len(OWNER_MODULES)} scientific owner ASTs unchanged; negative controls passed.')

    snapshot = (ROOT / 'Server/steerlab_server/experiment/source_snapshot.py').read_text()
    check_source_snapshot(snapshot)
    for label, mutant in (
            ('blank lines parsed', snapshot.replace('        line = line.strip()\n        if line:\n            records.append',
                                                    '        line = line.strip()\n        if True:\n            records.append', 1)),
            ('status read after the bytes', snapshot.replace('    state = status(run_dir)\n', '', 1)
             .replace('"status": state,', '"status": status(run_dir),', 1)),
            ('an unfinished run preferred by default', snapshot.replace(
                'source_run or latest_completed_run(name, root) or latest_run(name, root)',
                'source_run or latest_run(name, root)', 1)),
            ("a run's number in its millisecond compared as text", snapshot.replace(
                'int(match.group(2) or 1)', "match.group(2) or ''", 1)),
            ("a run's stamp compared as text, not as its time", snapshot.replace(
                'return stamp_time(match.group(1)), int(', 'return match.group(1), int(', 1)),
            ("the Mac's spelling of a stamp not read as a time", snapshot.replace(
                'T([0-9]{9})Z)(?=-|', 'T([0-9]{9})Q)(?=-|', 1)),
            ("another study's run read", snapshot.replace(
                ' and run_study(directory) in (None, name)', '', 1)),
            ('a panel run analyzed by default', snapshot.replace(
                'RUN_KINDS_ANALYZED = (ORDINARY_RUN,)',
                'RUN_KINDS_ANALYZED = (ORDINARY_RUN, MAC_PANEL_RUN)', 1)),
            ('another folder name read as a run', snapshot.replace(
                'ORDINARY_RUN = "run"', 'ORDINARY_RUN = "sweep"', 1)),
            ('a kind reassigned after it is declared',
             snapshot + '\nRUN_KINDS_ANALYZED = RUN_KINDS_EXPORTED\n')):
        assert mutant != snapshot, 'Mutation control did not apply: ' + label
        try:
            check_source_snapshot(mutant)
        except AssertionError:
            continue
        raise AssertionError('Negative control was accepted: ' + label)
    print('source_snapshot record reading matches its pinned source; mutation controls passed.')

    for name in ('lens_store', 'qualification', 'g0'):
        before, after = read(name, 'jlens')
        check_lens(before, after)
        # Run mutations through the SAME gate, including its normalization.
        must_refuse(before, before, 'removed migration: ' + name)
        must_refuse(before, after.replace(NEW_CALL, NEW_CALL.replace(', root)', ', None)'), 1), 'wrong root: ' + name)
        check_lens(before, ast.unparse(ast.parse(after)) + '\n')
        changed = ast.parse(after)
        function = next(n for n in ast.walk(changed) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
        function.body.insert(0, ast.parse('raise RuntimeError("audit mutation")').body[0])
        must_refuse(before, ast.unparse(changed) + '\n', 'changed consumer body: ' + name)
    print('Three lens consumers contain the required relocation calls and only declared changes; mutation controls passed.')


if __name__ == '__main__':
    main()
