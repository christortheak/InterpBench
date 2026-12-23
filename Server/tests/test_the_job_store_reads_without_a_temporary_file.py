"""The job store reads its own list without a file in the temporary folder.

A controller's first act is to read every job, newest first. SQLite sorts
that read, and a sort larger than its page cache goes to a file in the
machine's temporary folder. On a compute node where that file could not be
made, the read failed with "unable to open database file" although the
database itself was open, and the controller exited before it served. The
store now keeps SQLite's temporary storage in memory, where every such read
already holds its rows.
"""
import os
import sqlite3
import subprocess
import sys
import textwrap

import pytest

from steerlab_server.api.jobs import DurableJobStore


def test_every_connection_keeps_its_temporary_storage_in_memory(tmp_path):
    store = DurableJobStore(str(tmp_path / "jobs.sqlite"))
    # 2 is MEMORY (0 is the build's default, 1 is a file).
    assert store._connect().execute("PRAGMA temp_store").fetchone()[0] == 2


def test_a_failed_first_read_names_the_store(tmp_path, monkeypatch):
    path = str(tmp_path / "jobs.sqlite")
    store = DurableJobStore(path)

    def refused(self):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(DurableJobStore, "_connect", refused)
    with pytest.raises(sqlite3.OperationalError) as caught:
        store.load_all()
    assert str(caught.value) == (
        "unable to open database file: the job list could not be read from "
        + path)


# A process that may open exactly one more file: the database, and no
# temporary file beside it. The control is the ordered read on a plain
# connection, which must fail; where it does not fail, this machine's SQLite
# did not need the file and the case proves nothing, so it says so. The same
# statement then runs on the store's own connection. Reading the jobs
# themselves opens a second connection for their logs, so the limit is put
# back before the whole list is read through the store.
_SCRIPT = textwrap.dedent('''
    import os, resource, sqlite3, sys
    from steerlab_server.api.jobs import DurableJobStore

    ORDERED = "SELECT * FROM jobs ORDER BY created_at DESC"
    path = sys.argv[1]
    store = DurableJobStore(path)
    conn = sqlite3.connect(path)
    conn.executemany(
        "INSERT INTO jobs (id, kind, status, created_at, result_json) "
        "VALUES (?, 'run', 'succeeded', ?, ?)",
        ((f"job-{i}", float((i * 7919) % 1000), '"' + "x" * 60000 + '"')
         for i in range(400)))
    conn.commit()
    conn.close()

    highest = max(int(name) for name in os.listdir("/dev/fd")
                  if name.isdigit() and int(name) < 4096)
    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (highest + 1, before[1]))

    plain = sqlite3.connect(path)
    try:
        list(plain.execute(ORDERED))
        print("CONTROL-READ-WITHOUT-A-FILE")
        sys.exit(0)
    except sqlite3.OperationalError as exc:
        print("CONTROL", exc)
    plain.close()

    own = store._connect()
    print("STORE", len(list(own.execute(ORDERED))))
    own.close()

    resource.setrlimit(resource.RLIMIT_NOFILE, before)
    jobs = store.load_all()
    stamps = [job.created_at for job in jobs.values()]
    print("READ", len(jobs), stamps == sorted(stamps, reverse=True))
''')


@pytest.mark.skipif(not os.path.isdir("/dev/fd"),
                    reason="needs /dev/fd to count this process's open files")
def test_the_whole_list_is_read_where_no_temporary_file_can_be_made(tmp_path):
    script = tmp_path / "read.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    env = dict(os.environ,
               PYTHONPATH=os.pathsep.join(filter(None, [
                   os.getcwd(), os.environ.get("PYTHONPATH")])))
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "store" / "jobs.sqlite")],
        capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = done.stdout.splitlines()
    if "CONTROL-READ-WITHOUT-A-FILE" in lines:
        pytest.skip("this SQLite sorted the control read without a file")
    assert lines == ["CONTROL unable to open database file", "STORE 400",
                     "READ 400 True"]
