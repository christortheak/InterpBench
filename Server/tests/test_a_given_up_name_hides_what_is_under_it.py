"""A name that was given up hides what is under it.

A settlement gives an archive's name up when its publisher is gone and
nothing can be kept under it. A publisher that was wrongly taken for
gone, and was then stopped, could still leave a file under that name
that no settlement may move: an empty file nobody recorded creating, a
closed compressed stream over an archive that was cut, or a file a
settlement was stopped over as it took it. No marker hid such a file, so
by its name it was the run's newest archive: the run listing and the
name rule gave it as the run's evidence, and the earlier verified
archive as superseded, until a later archive was published.

The file that says a name was given up (``<archive>.withdrawn``) now
hides whatever is under that name, as a marker does, for as long as it
is there. A whole archive that comes under such a name is still kept:
the next settlement reads it, removes that file, and the name is the
archive's own from then on.
"""
import gzip
import json
import os
import shutil
import time

import pytest

from steerlab_server.experiment import bundles, catalog, evidence_archives

import test_a_file_that_comes_under_a_name_as_it_is_given_up_is_nobodys_evidence as came
import test_an_archive_being_published_is_not_yet_the_runs_evidence as making

LEFT = ["an empty file nobody recorded creating",
        "a closed stream with its archive cut",
        "cut short, and the claim is used"]


def _left_under_a_given_up_name(tmp_path, monkeypatch, left):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = came._apart(tmp_path, run)
    second = came._second(run)
    if left.startswith("an empty file"):
        wrote, said = b"", {}
    elif left.startswith("a closed stream"):
        wrote, said = gzip.compress(gzip.decompress(data)[:2048]), {"created": True}
    else:
        wrote, said = data[:3000], {"created": True}
    with open(second, "wb") as handle:
        handle.write(wrote)
    came._given_up(second, pid=making._a_process_that_has_ended(), **said)
    if left.startswith("cut short"):
        # A settlement recorded that it was taking the file, and was
        # stopped before it moved it: no settlement moves it after that.
        with open(second + came.GIVEN_UP, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"aside": "a-token"}) + "\n")
    return root, run, first, made, second, wrote


def _listed(root, run):
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(run)]
    return listed


@pytest.mark.parametrize("left", LEFT)
def test_what_is_left_under_a_given_up_name_is_nobodys_evidence(
        tmp_path, monkeypatch, left):
    root, run, first, made, second, wrote = _left_under_a_given_up_name(
        tmp_path, monkeypatch, left)
    # Before any settlement has looked, and after several.
    for _decision in range(3):
        came._the_first_is_the_evidence(root, run, first)
        listed = _listed(root, run)
        assert os.path.basename(second) not in listed.files
        assert evidence_archives.superseded_evidence_archives(os.listdir(run)) == []
        came._settle(run)
    # Nothing was moved or removed: it is there for a person to look at.
    with open(second, "rb") as handle:
        assert handle.read() == wrote
    assert os.path.exists(second + came.GIVEN_UP)


@pytest.mark.parametrize("left", LEFT)
def test_a_later_archive_does_not_bring_it_back_as_a_superseded_one(
        tmp_path, monkeypatch, left):
    """The file that says the name was given up used to go once the run
    had a later archive. With a file still under the name, that would
    list the file as an archive of the run, superseded."""
    root, run, first, made, second, wrote = _left_under_a_given_up_name(
        tmp_path, monkeypatch, left)
    third = came._second(run, 2)
    shutil.copyfile(made["bundlePath"], third)
    for _decision in range(2):
        came._settle(run)
        # A sweep on its own (a failure's packager runs one) keeps nothing
        # back for a settlement to look at: it must leave the file hidden.
        evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    names = os.listdir(run)
    assert os.path.basename(second) + came.GIVEN_UP in names
    assert came._not_whole_by_name(run) == []
    assert evidence_archives.run_evidence_archive(names) == os.path.basename(third)
    assert os.path.basename(second) not in (
        evidence_archives.superseded_evidence_archives(names))
    assert os.path.basename(second) not in _listed(root, run).files


def test_a_whole_archive_under_a_given_up_name_is_hidden_until_it_is_read(
        tmp_path, monkeypatch):
    """A whole archive under a given-up name is kept, as before. Until a
    settlement has read it as whole it is hidden like anything else
    there: nothing has read it yet."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = came._apart(tmp_path, run)
    second = came._second(run)
    shutil.copyfile(made["bundlePath"], second)
    came._given_up(second, created=True, pid=making._a_process_that_has_ended())
    came._the_first_is_the_evidence(root, run, first)
    came._settle(run)
    names = os.listdir(run)
    assert os.path.basename(second) + came.GIVEN_UP not in names
    assert evidence_archives.run_evidence_archive(names) == os.path.basename(second)
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert _listed(root, run).evidenceBundle == os.path.basename(second)


def test_the_next_archive_does_not_take_a_given_up_name(tmp_path, monkeypatch):
    """Hidden is not free: no publisher takes the name, with or without
    a file under it."""
    root, run, first, made, second, wrote = _left_under_a_given_up_name(
        tmp_path, monkeypatch, LEFT[1])
    run_id = os.path.basename(run)
    assert evidence_archives.next_archive_name(run_id, os.listdir(run)) == (
        os.path.basename(came._second(run, 2)))


def test_the_log_no_longer_says_that_nothing_hides_the_file(tmp_path, monkeypatch):
    root, run, first, made, second, wrote = _left_under_a_given_up_name(
        tmp_path, monkeypatch, LEFT[1])
    logged = []
    came._settle(run, logged.append)
    assert len(logged) == 1 and "look at it" in logged[0], logged
    assert "No marker hides it" not in logged[0]
    assert "hidden" in logged[0]
