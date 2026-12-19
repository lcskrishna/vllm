"""collect.py and publish.sh, on copies of two nightlies in dashboard/: 2026-12-06,
finished, and 2026-12-07, in progress, with the benchmark numbers blanked out.
dashboard/atomesh/ has two ATOM nightlies with made-up results: 2026-12-07, and
2026-12-05, a night without the matrix run. dashboard/aiter/ has an AITER
nightly with made-up results, 2026-12-04, a night with neither of the others.
Runs under pytest, or on its own: python3 test_dashboard.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

T = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(T, "dashboard")
DASH = os.path.join(T, "..", "dashboard")
PUBLISH = os.path.join(DASH, "publish.sh")
DATA = "data/crusoe-vllm-di-nightly"
sys.path.insert(0, DASH)
import collect  # noqa: E402

GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("MX_")}
GIT_ENV.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")

# Moves main on and rejects the push, as if someone else had pushed first: once,
# or every time while reject-always exists.
HOOK = """#!/bin/sh
[ -e reject-once ] || [ -e reject-always ] || exit 0
rm -f reject-once
unset GIT_QUARANTINE_PATH GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_AUTHOR_NAME=Other GIT_AUTHOR_EMAIL=other@example.com GIT_COMMITTER_NAME=Other GIT_COMMITTER_EMAIL=other@example.com
git update-ref refs/heads/main "$(git commit-tree -p refs/heads/main -m "someone else's commit" "refs/heads/main^{tree}")"
exit 1
"""


def night(date):
    return os.path.join(FIXTURES, date)


def by_cell(doc):
    return {(c["model"], c["layout"]): c for c in doc["cells"]}


def runs_copy(tmp, *dates):
    runs = os.path.join(tmp, "runs")
    for d in dates:
        shutil.copytree(night(d), os.path.join(runs, d))
    return runs


def edit(path, old, new):
    with open(path) as f:
        text = f.read()
    assert old in text, (path, old)
    with open(path, "w") as f:
        f.write(text.replace(old, new))


def atom_copy(runs, date, as_date=None, part="atomesh"):
    """Copy the nightly of date in the fixtures' part folder, ATOM's by default, into runs/<part>/,
    moved to as_date if given; where it went."""
    dest = os.path.join(runs, part, as_date or date)
    shutil.copytree(os.path.join(FIXTURES, part, date), dest)
    if as_date:
        for name in ("result.json", "summary.md"):
            edit(os.path.join(dest, name), date, as_date)
    return dest


def aiter_copy(runs, as_date):
    """Copy the AITER nightly into runs/aiter/, moved to as_date; where it went."""
    return atom_copy(runs, "2026-12-04", as_date, part="aiter")


def files(top):
    out = {}
    for d, _, names in os.walk(top):
        for n in names:
            with open(os.path.join(d, n), "rb") as f:
                out[os.path.relpath(os.path.join(d, n), top)] = f.read()
    return out


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, check=True, capture_output=True, text=True).stdout


def remote(tmp):
    """A bare repo standing in for the dashboard, with files outside the data folder."""
    bare, seed = os.path.join(tmp, "remote.git"), os.path.join(tmp, "seed")
    git("init", "-q", "--bare", "-b", "main", bare)
    git("config", "uploadpack.allowFilter", "true", cwd=bare)
    git("init", "-q", "-b", "main", seed)
    for rel, text in (("README.md", "dashboard\n"), ("docs/index.html", "<html></html>\n"),
                      ("data/other/x.json", "{}\n")):
        os.makedirs(os.path.dirname(os.path.join(seed, rel)), exist_ok=True)
        with open(os.path.join(seed, rel), "w") as f:
            f.write(text)
    git("add", "-A", cwd=seed)
    git("-c", "user.name=Seed", "-c", "user.email=seed@example.com", "commit", "-qm", "init", cwd=seed)
    git("push", "-q", bare, "main", cwd=seed)
    return bare


def publish(tmp, runs, *args):
    env = dict(GIT_ENV, MX_DASH_REPO="file://" + os.path.join(tmp, "remote.git"),
               MX_DASH_CLONE=os.path.join(tmp, "clone"), MX_DASH_NAME="Test Publisher",
               MX_DASH_EMAIL="publisher@example.com", MX_DASH_RETRY_S="0")
    return subprocess.run([PUBLISH, *args, runs], env=env, capture_output=True, text=True)


def changed(bare):
    return git("diff-tree", "--no-commit-id", "--name-only", "-r", "main", cwd=bare).split()


def subjects(bare):
    return git("log", "--format=%s", "main", cwd=bare).splitlines()


def test_finished_night():
    doc = collect.collect_run(night("2026-12-06"))
    run = doc["run"]
    assert run["state"] == "finished"
    assert (run["started"], run["ended"], run["duration_minutes"]) == ("2026-12-05T20:07:00Z", "2026-12-06T06:09:00Z", 602)
    assert doc["generated_at"] == run["updated"] == run["ended"]
    assert (run["vllm_version"], run["code"]) == ("0.35.0rc1.dev290+gf8d351340", "9ab4d9b on csrikris-crusoe")
    assert (run["expected_failures"], run["excluded_nodes"]) == (["glm_2p1d-ep"], ["crsuse2-m2m-v3-093"])
    assert run["log_root"] == "/shared_nfs/csrikris/logs"
    assert doc["counts"] == {"pass": 16, "fail": 10, "xfail": 1, "running": 0, "queued": 0, "not_run": 0}
    assert (doc["total"], len(doc["models"]), len(doc["layouts"])) == (27, 6, 8)
    cells = by_cell(doc)
    glm = cells[("GLM-5.2-FP8", "2P1D EP")]
    assert (glm["id"], glm["verdict"], glm["class"], glm["tries"]) == ("glm_2p1d-ep", "XFAIL", "bringup", 1)
    mm = cells[("MiniMax-M3-MXFP8", "2P1D TP8")]
    assert (mm["verdict"], mm["score"], mm["tries"], mm["job"], mm["note"]) == ("PASS", 0.912813, 2, 387220, None)
    assert [(a["try"], a["verdict"], a["class"], a["minutes"], a["nodes"]) for a in mm["attempts"]] == [
        (1, "FAIL", "bringup", 91, "081,082,083"), (2, "PASS", "pass", 6, "081,082,083")]
    dsv4 = cells[("DeepSeek-V4-Pro", "2P1D EP")]
    assert (dsv4["verdict"], dsv4["class"], len(dsv4["attempts"])) == ("FAIL", "bringup", 2)
    assert "exited while waiting" in dsv4["note"]
    assert not any((c["id"] or "").endswith("_bench") for c in doc["cells"])
    assert collect.check_doc(doc) == []


def test_night_in_progress():
    doc = collect.collect_run(night("2026-12-07"))
    run = doc["run"]
    assert (run["state"], run["ended"], run["updated"]) == ("in_progress", None, "2026-12-07T09:04:00Z")
    assert doc["counts"] == {"pass": 2, "fail": 7, "xfail": 1, "running": 1, "queued": 16, "not_run": 0}
    cells = by_cell(doc)
    dsv4 = cells[("DeepSeek-V4-Pro", "2P1D EP")]
    assert (dsv4["verdict"], dsv4["job"], dsv4["tries"]) == ("RUNNING", 391001, 2)
    assert (dsv4["attempts"][-1]["verdict"], dsv4["attempts"][-1]["minutes"]) == ("RUNNING", 30)
    queued = cells[("DeepSeek-V4-Pro", "1P1D TP8")]
    assert (queued["verdict"], queued["id"], queued["attempts"]) == ("QUEUED", "dsv4_1p1d-tp8", [])
    # Kimi-K3 hasn't had an attempt, so its drive.py id is unknown.
    assert (cells[("Kimi-K3", "2P2D EP")]["verdict"], cells[("Kimi-K3", "2P2D EP")]["id"]) == ("QUEUED", None)


def test_stopped_night_shows_queued_cells_as_not_run():
    with tempfile.TemporaryDirectory() as tmp:
        runs = runs_copy(tmp, "2026-12-07")
        edit(os.path.join(runs, "2026-12-07", "summary.md"), "in progress, updated 14:34 IST",
             "stopped at 00:37 IST (Stop: SIGTERM)")
        doc = collect.collect_run(os.path.join(runs, "2026-12-07"))
    run = doc["run"]
    assert (run["state"], run["stop_reason"], run["ended"]) == ("stopped", "Stop: SIGTERM", "2026-12-07T19:07:00Z")
    assert run["duration_minutes"] == 23 * 60
    assert (doc["counts"]["queued"], doc["counts"]["not_run"], doc["counts"]["running"]) == (0, 16, 1)


def test_runs_that_dont_parse_are_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        runs = runs_copy(tmp, "2026-12-06", "2026-12-07")
        os.makedirs(os.path.join(runs, "2026-12-08"))
        edit(os.path.join(runs, "2026-12-06", "summary.md"), "16 of 27 cells passed", "15 of 27 cells passed")
        out = os.path.join(tmp, "out")
        wrote, skipped = collect.collect([os.path.join(runs, d) for d in ("2026-12-06", "2026-12-07", "2026-12-08")], out)
        assert [(os.path.basename(r), why) for r, why in skipped] == [
            ("2026-12-06", "the accuracy table doesn't match the Accuracy line (pass)"), ("2026-12-08", "no summary.md yet")]
        assert collect.history_dates(out) == ["2026-12-07"]
        assert collect.main(["--out", out, os.path.join(runs, "2026-12-08")]) == 0
        assert collect.main(["--out", out, os.path.join(runs, "2026-12-06")]) == 1
        edit(os.path.join(runs, "2026-12-07", "summary.md"), "| PASS 0.9500 |", "| PASS 0.9500 | extra |")
        assert "columns" in collect.collect([os.path.join(runs, "2026-12-07")], out)[1][0][1]


def test_collecting_again_changes_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        nights = [night("2026-12-06"), night("2026-12-07")]
        wrote, skipped = collect.collect(nights, out)
        assert (len(wrote), skipped) == (4, [])
        before = files(out)
        assert collect.collect(nights, out) == ([], [])
        assert files(out) == before
        assert collect.check_dir(out) == []
        with open(os.path.join(out, "latest.json")) as f:
            assert json.load(f)["run"]["date"] == "2026-12-07"


def test_history_index_and_pruning():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        collect.collect([night("2026-12-06"), night("2026-12-07")], out)
        with open(os.path.join(out, "history", "2026-12-06.json")) as f:
            doc = json.load(f)
        # 91 and 90 days before the newest night, and 14 more recent ones.
        older = ["2026-09-07", "2026-09-08"] + [f"2026-11-{d}" for d in range(22, 31)] + [f"2026-12-0{d}" for d in range(1, 6)]
        for date in older:
            with open(os.path.join(out, "history", f"{date}.json"), "w") as f:
                f.write(collect.dump(dict(doc, run=dict(doc["run"], date=date))))
        collect.collect([night("2026-12-07")], out)
        assert "2026-09-07" not in collect.history_dates(out)
        with open(os.path.join(out, "history", "index.json")) as f:
            nights = json.load(f)["nights"]
        assert [n["date"] for n in nights] == ["2026-12-07", "2026-12-06"] + sorted(older[1:], reverse=True)
        assert ["cells" in n for n in nights] == [True] * 14 + [False] * 3
        assert nights[1]["cells"]["MiniMax-M3-MXFP8|2P1D TP8"] == "PASS 0.9128 (2 tries)"
        assert nights[1]["cells"]["GLM-5.2-FP8|2P1D EP"] == "XFAIL bringup"
        assert nights[0]["cells"]["DeepSeek-V4-Pro|2P1D EP"] == "RUNNING job 391001 (2 tries)"
        assert nights[0]["counts"]["queued"] == 16 and nights[0]["total"] == 27
        assert collect.check_dir(out) == []


def test_check_dir_reports_problems():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        collect.collect([night("2026-12-06")], out)
        path = os.path.join(out, "history", "2026-12-06.json")
        with open(path) as f:
            doc = json.load(f)
        doc["cells"][0]["verdict"] = "MAYBE"
        doc["cells"][1]["score"] = "0.9"
        doc["cells"][2]["layout"] = "3P1D TP8"
        with open(path, "w") as f:
            f.write(collect.dump(doc))
        open(os.path.join(out, "stray.txt"), "w").close()
        problems = collect.check_dir(out)
        for want in ("verdict 'MAYBE'", "don't match the cells", "stray.txt doesn't belong", "latest.json is not",
                     "score '0.9' is not a number", "3P1D TP8: the model or layout is not in models and layouts"):
            assert any(want in p for p in problems), (want, problems)


def test_notes_are_cleaned():
    note = "auth failed hf_abcdefghijklmnop with Bearer abc.def and ghp_0123456789abcdef, token=s3cret"
    clean = collect.clean_note(note)
    assert clean.count("[redacted]") == 4 and not any(s in clean for s in ("hf_a", "abc.def", "ghp_", "s3cret"))
    assert collect.clean_note("-") is None and collect.clean_note("") is None
    assert collect.clean_note("a\tb\n c") == "a b c"
    long = collect.clean_note("x" * 500)
    assert len(long) == 200 and long.endswith("...")


def test_atom_run_joins_its_night():
    doc = collect.collect_run(night("2026-12-07"))
    atom = doc["atom"]
    assert (atom["date"], atom["started"], atom["updated"]) == ("2026-12-07", "2026-12-07T04:42:00Z", "2026-12-07T09:35:00Z")
    # ATOM's last cell ended after the matrix last updated summary.md.
    assert (doc["generated_at"], doc["run"]["updated"]) == ("2026-12-07T09:35:00Z", "2026-12-07T09:04:00Z")
    assert atom["commit"] == "a1b2c3d Run ATOMesh cells nightly on Crusoe from an outside host"
    assert (atom["counts"], atom["total"]) == ({"pass": 1, "fail": 1, "not_run": 0}, 2)
    tp8, ep16 = atom["cells"]
    assert (tp8["model"], tp8["topology"], tp8["connector"]) == ("Kimi-K3-MXFP4", "1P1D TP8", "MoRI IO")
    assert (tp8["verdict"], tp8["strict"], tp8["flexible"], tp8["threshold"], tp8["job"], tp8["note"]) == (
        "PASS", 0.935, 0.9375, 0.9, 391100, None)
    assert (tp8["state"], tp8["exit_code"]) == ("COMPLETED", "0:0")
    assert tp8["log"].endswith("-1p1d-tp8-moriio-gsm8k-accuracy-local-20261207044217/slurm_job-391100")
    assert (ep16["topology"], ep16["verdict"], ep16["flexible"], ep16["note"]) == (
        "2P2D DPA16 EP16 LL", "FAIL", 0.825, "exact_match,flexible-extract 0.8250 below 0.9")
    assert collect.check_doc(doc) == []
    assert collect.collect_run(night("2026-12-06"))["atom"] is None


def test_night_with_only_an_atom_run():
    doc = collect.collect_run(night("2026-12-05"))
    assert (doc["run"], doc["total"], doc["models"], doc["layouts"], doc["cells"]) == (None, 0, [], [], [])
    assert doc["counts"] == dict.fromkeys(collect.COUNT_KEYS, 0)
    atom = doc["atom"]
    # Started 01:45 IST, the day before in UTC.
    assert (atom["started"], doc["generated_at"]) == ("2026-12-04T20:15:00Z", "2026-12-04T22:50:00Z")
    assert atom["counts"] == {"pass": 1, "fail": 0, "not_run": 1}
    ep16 = atom["cells"][1]
    assert (ep16["verdict"], ep16["job"], ep16["log"], ep16["strict"], ep16["note"]) == (
        "NOT_RUN", None, None, None, "no room in the node budget")
    assert collect.check_doc(doc) == []


def test_atom_runs_that_dont_parse_are_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        runs = runs_copy(tmp, "2026-12-07")
        result = os.path.join(atom_copy(runs, "2026-12-07"), "result.json")
        run_dir, out = os.path.join(runs, "2026-12-07"), os.path.join(tmp, "out")
        with open(result) as f:
            text = f.read()
        # Cut short as crusoe_nightly.py rewrites it, a verdict it doesn't write, and the wrong night.
        for broken, why in ((text[:100], "ATOM result.json is not JSON"),
                            (text.replace('"PASS"', '"MAYBE"'), "verdict 'MAYBE' is not PASS, FAIL or NOT RUN"),
                            (text.replace('"2026-12-07 10:12"', '"2026-12-06 10:12"'), "started on another day")):
            with open(result, "w") as f:
                f.write(broken)
            assert why in collect.collect([run_dir], out)[1][0][1]
            assert collect.main(["--out", out, run_dir]) == 1
        assert collect.history_dates(out) == []
        # Until its first cell ends, crusoe_nightly.py has written nothing.
        os.remove(result)
        assert collect.collect([run_dir], out)[1] == []
        with open(os.path.join(out, "latest.json")) as f:
            assert json.load(f)["atom"] is None
        os.makedirs(os.path.join(runs, "atomesh", "2026-12-08"))
        assert collect.main(["--out", out, os.path.join(runs, "2026-12-08")]) == 0


def test_atom_in_the_history_index():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        collect.collect([night("2026-12-05"), night("2026-12-06"), night("2026-12-07")], out)
        with open(os.path.join(out, "history", "index.json")) as f:
            nights = json.load(f)["nights"]
        assert [(n["date"], n["state"], n["total"]) for n in nights] == [
            ("2026-12-07", "in_progress", 27), ("2026-12-06", "finished", 27), ("2026-12-05", None, 0)]
        assert nights[0]["atom"] == {"total": 2, "counts": {"pass": 1, "fail": 1, "not_run": 0}, "cells": {
            "kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k": "PASS 0.9375",
            "kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k": "FAIL 0.8250"}}
        assert nights[1]["atom"] is None and nights[2]["cells"] == {}
        assert nights[2]["atom"]["cells"]["kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-moriio-gsm8k"] == "NOT_RUN"
        assert collect.check_dir(out) == []


def test_check_dir_reports_atom_problems():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        collect.collect([night("2026-12-05"), night("2026-12-07")], out)

        def change(date, how):
            path = os.path.join(out, "history", f"{date}.json")
            with open(path) as f:
                doc = json.load(f)
            how(doc)
            with open(path, "w") as f:
                f.write(collect.dump(doc))

        def cells(doc):
            doc["atom"]["cells"][0]["verdict"] = "NOT RUN"
            doc["atom"]["cells"][1]["flexible"] = "0.8"
            doc["atom"]["date"] = "2026-12-06"

        change("2026-12-07", cells)
        change("2026-12-05", lambda doc: doc.update(atom=None))
        problems = collect.check_dir(out)
        for want in ("verdict 'NOT RUN' is not one of PASS, FAIL, NOT_RUN", "flexible '0.8' is not a number",
                     "atom.counts", "history/2026-12-07.json: atom.date is '2026-12-06'",
                     "history/2026-12-05.json: run, atom and aiter are all null"):
            assert any(want in p for p in problems), (want, problems)


def test_aiter_run_joins_its_night():
    with tempfile.TemporaryDirectory() as tmp:
        runs = runs_copy(tmp, "2026-12-07")
        atom_copy(runs, "2026-12-07")
        aiter_copy(runs, "2026-12-07")
        doc = collect.collect_run(os.path.join(runs, "2026-12-07"))
    aiter = doc["aiter"]
    assert (aiter["date"], aiter["started"], aiter["updated"]) == ("2026-12-07", "2026-12-07T10:50:00Z", "2026-12-07T12:25:00Z")
    # AITER's last case ended after ATOM's last cell.
    assert (doc["generated_at"], doc["atom"]["updated"]) == ("2026-12-07T12:25:00Z", "2026-12-07T09:35:00Z")
    assert (aiter["commit"], aiter["sha"], aiter["repo"], aiter["ref"]) == (
        "0123456789 Make up an AITER commit for the dashboard tests", "0123456789abcdef0123456789abcdef01234567",
        "ROCm/aiter", "main")
    assert (aiter["images_from"], aiter["harness"], aiter["build_note"]) == (
        "2026-12-07", "1a2b3c4d5e Serve the matrix models from their Hugging Face cache dirs", None)
    assert aiter["router_image"].startswith("vllm/vllm-router@sha256:abcdef")
    assert (aiter["counts"], aiter["total"]) == ({"pass": 1, "fail": 1, "not_run": 0}, 2)
    tp8, ep16 = aiter["cells"]
    assert (tp8["model"], tp8["topology"], tp8["connector"]) == ("DeepSeek-V4-Pro", "1P1D TP8", "MoRI IO")
    assert (tp8["verdict"], tp8["score"], tp8["strict"], tp8["flexible"], tp8["threshold"], tp8["job"]) == (
        "PASS", 0.9481, 0.9481, 0.9462, 0.9, 390100)
    assert (tp8["state"], tp8["exit_code"], tp8["note"]) == ("COMPLETED", "0:0", None)
    assert tp8["log"] == "/shared_nfs/csrikris/aiter-di/logs/vllm-disagg-pd-390100.log"
    # Spur's sacct didn't answer for this one.
    assert (ep16["topology"], ep16["verdict"], ep16["score"], ep16["state"], ep16["note"]) == (
        "2P2D EP16", "FAIL", 0.8712, None, "exact_match=0.871200 < threshold=0.90 (tasks=gsm8k).")
    assert collect.check_doc(doc) == []
    assert collect.collect_run(night("2026-12-07"))["aiter"] is None


def test_night_with_only_an_aiter_run():
    doc = collect.collect_run(night("2026-12-04"))
    assert (doc["run"], doc["atom"], doc["total"], doc["cells"]) == (None, None, 0, [])
    assert doc["generated_at"] == doc["aiter"]["updated"] == "2026-12-04T12:25:00Z"
    assert doc["aiter"]["counts"] == {"pass": 1, "fail": 1, "not_run": 0}
    assert collect.check_doc(doc) == []


def test_aiter_runs_that_dont_parse_are_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        runs = runs_copy(tmp, "2026-12-07")
        result = os.path.join(aiter_copy(runs, "2026-12-07"), "result.json")
        run_dir, out = os.path.join(runs, "2026-12-07"), os.path.join(tmp, "out")
        with open(result) as f:
            text = f.read()
        for broken, why in ((text[:100], "AITER result.json is not JSON"),
                            (text.replace('"PASS"', '"MAYBE"'), "verdict 'MAYBE' is not PASS, FAIL or NOT RUN"),
                            (text.replace('"cases"', '"cells"'), "AITER result.json has no cases"),
                            (text.replace('"2026-12-07 16:20"', '"2026-12-06 16:20"'), "started on another day")):
            with open(result, "w") as f:
                f.write(broken)
            assert why in collect.collect([run_dir], out)[1][0][1]
        assert collect.history_dates(out) == []
        # Until its first case ends, crusoe_nightly.py has written nothing.
        os.remove(result)
        assert collect.collect([run_dir], out)[1] == []
        with open(os.path.join(out, "latest.json")) as f:
            assert json.load(f)["aiter"] is None


def test_aiter_in_the_history_index():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        collect.collect([night("2026-12-04"), night("2026-12-06"), night("2026-12-07")], out)
        with open(os.path.join(out, "history", "index.json")) as f:
            nights = json.load(f)["nights"]
        assert [(n["date"], n["state"], n["total"]) for n in nights] == [
            ("2026-12-07", "in_progress", 27), ("2026-12-06", "finished", 27), ("2026-12-04", None, 0)]
        assert nights[2]["aiter"] == {"total": 2, "counts": {"pass": 1, "fail": 1, "not_run": 0}, "cells": {
            "dsv4-pro-1p1d-tp8": "PASS 0.9481", "dsv4-pro-2p2d-ep16": "FAIL 0.8712"}}
        assert nights[0]["aiter"] is None and nights[2]["atom"] is None
        assert collect.check_dir(out) == []


def test_check_dir_reports_aiter_problems():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        collect.collect([night("2026-12-04")], out)
        path = os.path.join(out, "history", "2026-12-04.json")
        with open(path) as f:
            doc = json.load(f)
        doc["aiter"]["cells"][0]["verdict"] = "MAYBE"
        doc["aiter"]["cells"][1]["score"] = "0.87"
        doc["aiter"]["date"] = "2026-12-03"
        with open(path, "w") as f:
            f.write(collect.dump(doc))
        problems = collect.check_dir(out)
        for want in ("AITER dsv4-pro-1p1d-tp8: verdict 'MAYBE' is not one of PASS, FAIL, NOT_RUN",
                     "AITER dsv4-pro-2p2d-ep16: score '0.87' is not a number", "aiter.counts",
                     "history/2026-12-04.json: aiter.date is '2026-12-03'"):
            assert any(want in p for p in problems), (want, problems)


def test_publish_pushes_only_the_data_folder():
    with tempfile.TemporaryDirectory() as tmp:
        bare = remote(tmp)
        runs = runs_copy(tmp, "2026-12-06", "2026-12-07")
        shutil.copytree(os.path.join(runs, "2026-12-06"), os.path.join(runs, "2026-12-05"))
        edit(os.path.join(runs, "2026-12-05", "summary.md"), "Ran from 2026-12-06", "Ran from 2026-12-05")
        shutil.copytree(os.path.join(runs, "2026-12-07"), os.path.join(runs, "2026-12-07-1200"))
        os.symlink("2026-12-07", os.path.join(runs, "latest"))
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert git("log", "-1", "--format=%an <%ae>", "main", cwd=bare).strip() == "Test Publisher <publisher@example.com>"
        assert subjects(bare) == ["data: crusoe-vllm-di-nightly 2026-12-07 in_progress 2/27 passed", "init"]
        assert changed(bare) == [f"{DATA}/history/2026-12-06.json", f"{DATA}/history/2026-12-07.json",
                                 f"{DATA}/history/index.json", f"{DATA}/latest.json"]
        clone = os.path.join(tmp, "clone")
        assert os.path.isdir(os.path.join(clone, DATA)) and not os.path.exists(os.path.join(clone, "docs"))
        assert not os.path.exists(os.path.join(clone, "data", "other"))

        p = publish(tmp, runs)
        assert p.returncode == 0 and "nothing changed" in p.stdout, p.stdout + p.stderr
        assert len(subjects(bare)) == 2

        p = publish(tmp, runs, "--backfill")
        assert p.returncode == 0, p.stdout + p.stderr
        assert changed(bare) == [f"{DATA}/history/2026-12-05.json", f"{DATA}/history/index.json"]
        assert subjects(bare)[0] == "data: crusoe-vllm-di-nightly backfill of 3 nightlies, through 2026-12-07 in_progress 2/27 passed"


def test_publish_resets_the_clone_and_dry_run_pushes_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        bare = remote(tmp)
        runs = runs_copy(tmp, "2026-12-06", "2026-12-07")
        assert publish(tmp, runs).returncode == 0
        clone = os.path.join(tmp, "clone")
        with open(os.path.join(clone, "README.md"), "a") as f:
            f.write("a local edit\n")
        open(os.path.join(clone, DATA, "stray.json"), "w").close()
        edit(os.path.join(runs, "2026-12-07", "summary.md"), "updated 14:34 IST", "updated 15:34 IST")
        p = publish(tmp, runs, "--dry-run")
        assert p.returncode == 0 and "dry run" in p.stdout and "latest.json" in p.stdout, p.stdout + p.stderr
        assert len(subjects(bare)) == 2
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert changed(bare) == [f"{DATA}/history/2026-12-07.json", f"{DATA}/history/index.json", f"{DATA}/latest.json"]
        assert git("show", "main:README.md", cwd=bare) == "dashboard\n"


def test_publish_retries_a_rejected_push():
    with tempfile.TemporaryDirectory() as tmp:
        bare = remote(tmp)
        hook = os.path.join(bare, "hooks", "pre-receive")
        with open(hook, "w") as f:
            f.write(HOOK)
        os.chmod(hook, 0o755)
        runs = runs_copy(tmp, "2026-12-06", "2026-12-07")
        open(os.path.join(bare, "reject-once"), "w").close()
        p = publish(tmp, runs)
        assert p.returncode == 0 and "push 1 of 3 failed" in p.stdout, p.stdout + p.stderr
        assert subjects(bare) == ["data: crusoe-vllm-di-nightly 2026-12-07 in_progress 2/27 passed",
                                  "someone else's commit", "init"]

        edit(os.path.join(runs, "2026-12-07", "summary.md"), "updated 14:34 IST", "updated 15:34 IST")
        open(os.path.join(bare, "reject-always"), "w").close()
        p = publish(tmp, runs)
        assert p.returncode == 1 and "gave up" in p.stdout, p.stdout + p.stderr
        assert subjects(bare)[:4] == ["someone else's commit"] * 3 + [
            "data: crusoe-vllm-di-nightly 2026-12-07 in_progress 2/27 passed"]


def test_publish_takes_atom_runs_and_nights_with_only_one():
    with tempfile.TemporaryDirectory() as tmp:
        bare = remote(tmp)
        runs = runs_copy(tmp, "2026-12-06", "2026-12-07")
        atom_copy(runs, "2026-12-07")
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert subjects(bare)[0] == "data: crusoe-vllm-di-nightly 2026-12-07 in_progress 2/27 passed, ATOM 1/2 passed"

        # A newer night that has only ATOM's directory is one of the two newest.
        atom = atom_copy(runs, "2026-12-05", "2026-12-08")
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert subjects(bare)[0] == "data: crusoe-vllm-di-nightly 2026-12-08 ATOM 1/2 passed"
        assert changed(bare) == [f"{DATA}/history/2026-12-08.json", f"{DATA}/history/index.json", f"{DATA}/latest.json"]
        p = publish(tmp, runs)
        assert p.returncode == 0 and "nothing changed" in p.stdout, p.stdout + p.stderr

        edit(os.path.join(atom, "result.json"), '"verdict": "NOT RUN"', '"verdict": "FAIL"')
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert changed(bare) == [f"{DATA}/history/2026-12-08.json", f"{DATA}/history/index.json", f"{DATA}/latest.json"]
        assert len(subjects(bare)) == 4


def test_publish_takes_aiter_runs_and_nights_with_only_one():
    with tempfile.TemporaryDirectory() as tmp:
        bare = remote(tmp)
        runs = runs_copy(tmp, "2026-12-06", "2026-12-07")
        atom_copy(runs, "2026-12-07")
        aiter_copy(runs, "2026-12-07")
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert subjects(bare)[0] == ("data: crusoe-vllm-di-nightly 2026-12-07 in_progress 2/27 passed, "
                                     "ATOM 1/2 passed, AITER 1/2 passed")

        # A newer night that has only AITER's directory is one of the two newest.
        aiter_copy(runs, "2026-12-08")
        p = publish(tmp, runs)
        assert p.returncode == 0, p.stdout + p.stderr
        assert subjects(bare)[0] == "data: crusoe-vllm-di-nightly 2026-12-08 AITER 1/2 passed"
        assert changed(bare) == [f"{DATA}/history/2026-12-08.json", f"{DATA}/history/index.json", f"{DATA}/latest.json"]


def test_publish_refuses_files_outside_the_data_folder():
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        git("init", "-q", "-b", "main", repo)
        for rel in (f"{DATA}/latest.json", "docs/index.html"):
            os.makedirs(os.path.dirname(os.path.join(repo, rel)), exist_ok=True)
            open(os.path.join(repo, rel), "w").close()

        def check_staged():
            return subprocess.run(["bash", "-c", 'source "$1"; check_staged "$2"', "test", PUBLISH, repo],
                                  env=GIT_ENV, capture_output=True, text=True)

        git("add", DATA, cwd=repo)
        assert check_staged().returncode == 0
        git("add", "docs", cwd=repo)
        p = check_staged()
        assert (p.returncode, p.stdout) == (1, "docs/index.html\n"), p


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"all {len(tests)} dashboard tests passed")
