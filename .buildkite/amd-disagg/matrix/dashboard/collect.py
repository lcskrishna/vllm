#!/usr/bin/env python3
"""collect.py: the JSON behind the Crusoe-vLLM-DI-nightly tab of AI-Frameworks-Dashboard's DI CI page.

    collect.py --out DIR RUN_DIR [RUN_DIR ...]
    collect.py --check DIR

Each RUN_DIR is one nightly's MX_STATE_DIR, named YYYY-MM-DD, holding the
summary.md and results.tsv that drive.py writes. summary.md gives the run header
and the accuracy grid, including expected-failure, running, queued and not-run
cells; results.tsv gives each attempt. Benchmarks are left out. Two nightlies
run after it, each from a crusoe_nightly.py that writes result.json and
summary.md: ATOM's, to atomesh/<date>/ next to RUN_DIR, whose cells join the
night as "atom", and AITER's, to aiter/<date>/, whose cases join it as "aiter".
A night may have any of the three runs, and RUN_DIR needn't exist if another
does; a night without the matrix run has null for "run" and no cells. DIR gets:

  history/<date>.json  one nightly; kept for KEEP_DAYS days before the newest
  history/index.json   every kept nightly's counts, newest first, plus each
                       cell's result for the newest STRIP_NIGHTS
  latest.json          the newest nightly, the same as its history file

The output depends only on the input files, so collecting a run again writes
nothing; publish.sh relies on that to skip commits when nothing changed. A night
whose summary.md or ATOM or AITER result.json doesn't parse is reported and left out, and
the exit code is 1. --check validates DIR as the dashboard's
scripts/validate_crusoe_vllm_di.py does.
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

SCHEMA_VERSION = 1
KEEP_DAYS = 90
STRIP_NIGHTS = 14
NOTE_CHARS = 200
MAX_BYTES = 100 * 1024
IST = timezone(timedelta(hours=5, minutes=30))
NIGHTLY = re.compile(r"\d{4}-\d{2}-\d{2}")
STATES = ("finished", "in_progress", "stopped")
VERDICTS = ("PASS", "FAIL", "XFAIL", "RUNNING", "QUEUED", "NOT_RUN")
COUNT_KEYS = ("pass", "fail", "xfail", "running", "queued", "not_run")
ATTEMPT_VERDICTS = ("PASS", "FAIL", "RUNNING", "CANCELLED")
ATOM_DIR = "atomesh"
AITER_DIR = "aiter"
# The verdicts of an ATOM cell or an AITER case.
RUNNER_VERDICTS = ("PASS", "FAIL", "NOT_RUN")
RUNNER_COUNT_KEYS = ("pass", "fail", "not_run")
# crusoe_nightly.py passes a cell whose gsm8k exact_match, flexible-extract, is at
# least this; result.json doesn't say.
ATOM_THRESHOLD = 0.90
SECRET = re.compile(r"\bhf_[A-Za-z0-9]{6,}|\bgh[pousr]_[A-Za-z0-9]{6,}|\bgithub_pat_\w{6,}|\bdckr_pat_[\w-]{6,}"
                    r"|\bBearer\s+\S+|(?i:\b(?:api[_-]?key|token|password|secret)\s*[=:]\s*\S+)")

# summary.md's first bullet: finished, in progress or stopped. Later times have
# no date; they are the first such time after the start.
FIRST = (
    ("finished", re.compile(r"Ran from (\S+ \S+) to (\S+) IST \((\d+) h (\d+) min\)\.")),
    ("in_progress", re.compile(r"Started (\S+ \S+) IST; in progress, updated (\S+) IST\.")),
    ("stopped", re.compile(r"Started (\S+ \S+) IST; stopped at (\S+) IST \((.*)\)\.")),
)
# drive.py's cell_text() for an accuracy cell: (pattern, verdict, detail).
CELL = (
    (re.compile(r"PASS(?: (?P<score>\d+(?:\.\d+)?))?(?: \((?P<tries>\d+) tries\))?"), "PASS", None),
    (re.compile(r"(?P<v>XFAIL|FAIL)(?: \d+/\d+)? \((?P<cls>[^()]*)\)(?: \((?P<tries>\d+) tries\))?"), None, None),
    (re.compile(r"running, job (?P<job>\d+|None|-)"), "RUNNING", None),
    (re.compile(r"submitting"), "RUNNING", "submitting"),
    (re.compile(r"retry queued"), "QUEUED", "retry queued"),
    (re.compile(r"queued"), "QUEUED", None),
    (re.compile(r"cancelled"), "QUEUED", "cancelled"),
    (re.compile(r"not run"), "NOT_RUN", None),
    (re.compile(r"skipped"), "NOT_RUN", "skipped"),
)
TALLY = (
    (re.compile(r"(\d+) of (\d+) cells passed"), ("pass", "total")),
    (re.compile(r"(\d+) passed"), ("pass",)),
    (re.compile(r"(\d+) failed as expected"), ("xfail",)),
    (re.compile(r"(\d+) failed"), ("fail",)),
    (re.compile(r"(\d+) skipped because the accuracy cell didn't pass"), ("skipped",)),
    (re.compile(r"(\d+) running"), ("running",)),
    (re.compile(r"(\d+) to go"), ("left",)),
    (re.compile(r"(\d+) not run"), ("left",)),
)
# An ATOM case is named for its model, prefill/decode topology and KV connector,
# e.g. kimi-k3-mxfp4-1p1d-tp8-moriio-gsm8k; the models as models_atomesh.yaml names them.
ATOM_CASE = re.compile(r"(?P<model>[a-z0-9.-]+?)-(?P<topology>\d+p\d+d(?:-[a-z0-9]+)*?)"
                       r"-(?P<connector>[a-z]+)-gsm8k")
ATOM_MODELS = {"kimi-k3-mxfp4": "Kimi-K3-MXFP4"}
ATOM_CONNECTORS = {"moriio": "MoRI IO"}
# AITER's crusoe_nightly.py runs only the workflow's vllm-router MoRIIO cases.
AITER_CONNECTOR = "MoRI IO"
GITHUB_REPO = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?")
# The first line of a crusoe_nightly.py summary.md, ATOM's or AITER's; result.json has only the start.
RUNNER_UPDATED = re.compile(r"- Started \S+ \S+ IST; updated (\S+) IST\.")


class ParseError(Exception):
    pass


def dash(v):
    return None if v in (None, "", "-") else v


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def clean_note(note):
    """A note as the tab shows it: on one line, with token-like strings redacted, at most NOTE_CHARS long."""
    note = dash(" ".join((note or "").split()))
    if note is None:
        return None
    note = SECRET.sub("[redacted]", note)
    return note if len(note) <= NOTE_CHARS else note[:NOTE_CHARS - 3] + "..."


def short_nodes(nodes):
    return dash(re.sub(r"crsuse\d+-m2m-v\d+-", "", nodes or ""))


def utc(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def later(start, hhmm, minutes=0):
    """The first HH:MM IST no earlier than `minutes` after start, give or take the
    minute that summary.md's truncated times can be off by."""
    t = datetime.strptime(f"{start:%Y-%m-%d} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    while t < start + timedelta(minutes=minutes - 2):
        t += timedelta(days=1)
    return t


def table(lines, i):
    """The markdown table starting at lines[i]: its rows as lists of cells, and the next line's index."""
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        line = lines[i].rstrip()
        if not line.endswith("|") or len(line) < 2:
            raise ParseError(f"line {i + 1} of summary.md is not a table row")
        cells = [c.strip() for c in line[1:-1].split("|")]
        if not all(re.fullmatch(r":?-+:?", c) for c in cells):
            rows.append(cells)
        i += 1
    return rows, i


def sections(text):
    """summary.md as (header bullets, {section title: first table's rows})."""
    lines = text.splitlines()
    bullets, tables, title, i = [], {}, None, 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            title = line[3:].strip()
        elif line.startswith("|") and title is not None:
            rows, i = table(lines, i)
            tables.setdefault(title, rows)
            continue
        elif line.startswith("- ") and title is None:
            bullets.append(line[2:].strip())
        i += 1
    return bullets, tables


def parse_tally(text):
    """`16 of 27 cells passed, 10 failed, 1 failed as expected, 0 not run` as a dict."""
    out = {}
    for part in text.split(", "):
        for pattern, keys in TALLY:
            m = pattern.fullmatch(part)
            if m:
                out.update(zip(keys, (int(g) for g in m.groups())))
                break
        else:
            raise ParseError(f"can't read {part!r} in the accuracy counts")
    return out


def parse_header(bullets):
    if not bullets:
        raise ParseError("summary.md has no header")
    run = {"state": None}
    for state, pattern in FIRST:
        m = pattern.fullmatch(bullets[0])
        if m:
            run["state"] = state
            break
    if not run["state"]:
        raise ParseError(f"can't read the first line of summary.md: {bullets[0]!r}")
    try:
        started = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        if state == "finished":
            duration = int(m.group(3)) * 60 + int(m.group(4))
            ended = updated = later(started, m.group(2), duration)
        else:
            updated = later(started, m.group(2))
            ended = updated if state == "stopped" else None
            duration = int((updated - started).total_seconds()) // 60
    except ValueError as e:
        raise ParseError(f"bad time in {bullets[0]!r}: {e}")
    run.update(started=utc(started), ended=utc(ended) if ended else None, updated=utc(updated),
               duration_minutes=duration, stop_reason=m.group(3) if state == "stopped" else None,
               vllm_version=None, vllm_image=None, router_image=None, code=None, log_root=None,
               expected_failures=[], excluded_nodes=[], remarks=[], benchmarks=None)
    tally = None
    for b in bullets[1:]:
        body = b[:-1] if b.endswith(".") else b
        key, _, rest = body.partition(": ")
        quoted = re.findall(r"`([^`]*)`", body)
        if key in ("Accuracy", "Accuracy so far"):
            tally = parse_tally(rest)
        elif key in ("Benchmarks", "Benchmarks so far"):
            run["benchmarks"] = rest
        elif key == "Code" and quoted:
            run["code"] = quoted[0]
        elif key == "vLLM image" and quoted:
            run["vllm_image"] = quoted[0]
            run["vllm_version"] = dash(quoted[1]) if len(quoted) > 1 else None
        elif key == "Router image" and quoted:
            run["router_image"] = quoted[0]
        elif key == "Expected failures":
            run["expected_failures"] = [] if rest == "none" else [x.strip() for x in rest.split(",") if x.strip()]
        elif key == "Nodes kept out of this run":
            run["excluded_nodes"] = [x.split(" (")[0].strip() for x in rest.split("; ") if x.strip()]
        elif key == "Job logs" and quoted:
            run["log_root"] = quoted[-1]
        elif body.startswith(("EP gate blocked", "No cell starts after")):
            run["remarks"].append(b)
    if tally is None:
        raise ParseError("summary.md has no Accuracy line")
    return run, tally


def parse_cell(text, over):
    """(verdict, class, score, tries, job, detail) of a grid cell's text; a run that's
    over shows its queued cells as not run."""
    for pattern, verdict, detail in CELL:
        m = pattern.fullmatch(text)
        if m:
            g = m.groupdict()
            verdict = verdict or g["v"]
            if verdict == "QUEUED" and over:
                verdict = "NOT_RUN"
            job = g.get("job")
            return (verdict, dash(g.get("cls")), number(g.get("score")),
                    int(g["tries"]) if g.get("tries") else None,
                    int(job) if job and job.isdigit() else None, detail)
    raise ParseError(f"can't read the accuracy cell {text!r}")


def read_results(path):
    """results.tsv as dicts; a row cut short while drive.py rewrote the file is skipped."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if not lines:
        return []
    cols = lines[0].split("\t")
    missing = {"id", "model", "layout", "attempt", "job", "verdict", "score", "nodes", "class", "note"} - set(cols)
    if missing:
        raise ParseError(f"results.tsv has no {', '.join(sorted(missing))} column")
    rows = []
    for line in lines[1:]:
        row = dict(zip(cols, line.split("\t", len(cols) - 1)))
        if len(row) == len(cols) and row["attempt"].isdigit():
            rows.append(row)
    return rows


def attempt_of(row, minutes):
    cls = dash(row["class"])
    verdict = row["verdict"]
    if verdict not in ("PASS", "FAIL"):
        verdict = "CANCELLED" if cls == "cancelled" else "FAIL" if dash(verdict) else "RUNNING"
    return {"try": int(row["attempt"]), "job": int(row["job"]) if row["job"].isdigit() else None,
            "verdict": verdict, "score": number(row["score"]), "class": cls, "nodes": short_nodes(row["nodes"]),
            "minutes": minutes, "image": dash(row.get("image")), "vllm": dash(row.get("vllm")),
            "note": clean_note(row["note"])}


def layout_label(slug):
    return slug.upper().replace("-", " ")


def runner_verdict(r, name):
    """The verdict of an ATOM cell or an AITER case, as the tab spells it."""
    verdict = str(r.get("verdict")).replace(" ", "_")
    if verdict not in RUNNER_VERDICTS:
        raise ParseError(f"{name} {r['case']}: verdict {r.get('verdict')!r} is not PASS, FAIL or NOT RUN")
    return verdict


def runner_counts(cells):
    counts = {k: 0 for k in RUNNER_COUNT_KEYS}
    for c in cells:
        counts[RUNNER_COUNT_KEYS[RUNNER_VERDICTS.index(c["verdict"])]] += 1
    return counts


def atom_cell(r):
    """One cell of ATOM's result.json as the tab shows it."""
    if not isinstance(r, dict) or not isinstance(r.get("case"), str) or not r["case"]:
        raise ParseError(f"ATOM result.json has a cell without a case: {r!r}")
    verdict = runner_verdict(r, "ATOM")
    m = ATOM_CASE.fullmatch(r["case"])
    scores = r.get("scores") if isinstance(r.get("scores"), dict) else {}
    job = str(r.get("job") or "")
    return {"case": r["case"], "model": ATOM_MODELS.get(m["model"], m["model"]) if m else r["case"],
            "topology": layout_label(m["topology"]) if m else None,
            "connector": ATOM_CONNECTORS.get(m["connector"], m["connector"].upper()) if m else None,
            "verdict": verdict, "strict": number(scores.get("exact_match,strict-match")),
            "flexible": number(scores.get("exact_match,flexible-extract")), "threshold": ATOM_THRESHOLD,
            "job": int(job) if job.isdigit() else None, "state": dash(r.get("state")),
            "exit_code": dash(r.get("exit_code")),
            "log": f"{r['log_root']}/slurm_job-{job}" if r.get("log_root") and job.isdigit() else None,
            "note": clean_note(r.get("note"))}


def aiter_cell(r):
    """One case of AITER's result.json as the tab shows it. The harness passes a case
    whose better exact_match, strict-match or flexible-extract, reaches the threshold."""
    if not isinstance(r, dict) or not isinstance(r.get("case"), str) or not r["case"]:
        raise ParseError(f"AITER result.json has a case without a name: {r!r}")
    verdict = runner_verdict(r, "AITER")
    scores = r.get("scores") if isinstance(r.get("scores"), dict) else {}
    job = str(r.get("job") or "")
    return {"case": r["case"], "model": dash(r.get("model")) or r["case"],
            "topology": dash(str(r.get("topology") or "").replace("-", " ")), "connector": AITER_CONNECTOR,
            "verdict": verdict, "score": number(r.get("score")),
            "strict": number(scores.get("exact_match,strict-match")),
            "flexible": number(scores.get("exact_match,flexible-extract")), "threshold": number(r.get("threshold")),
            "job": int(job) if job.isdigit() else None,
            # crusoe_nightly.py says unknown when Spur's sacct doesn't answer.
            "state": None if r.get("state") == "unknown" else dash(r.get("state")),
            "exit_code": dash(r.get("exit_code")), "log": dash(r.get("log")), "note": clean_note(r.get("note"))}


def read_runner_result(run_dir, name):
    """The result.json in run_dir of ATOM's or AITER's crusoe_nightly.py, which rewrites
    it after each cell, with the run's start and last update; None before the first."""
    date = os.path.basename(os.path.normpath(run_dir))
    try:
        with open(os.path.join(run_dir, "result.json"), encoding="utf-8", errors="replace") as f:
            result = json.load(f)
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise ParseError(f"{name} result.json is not JSON: {e}")
    if not isinstance(result, dict):
        raise ParseError(f"{name} result.json is not an object")
    try:
        started = datetime.strptime(str(result.get("started")), "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    except ValueError:
        raise ParseError(f"{name} result.json has no start time: {result.get('started')!r}")
    if f"{started:%Y-%m-%d}" != date:
        raise ParseError(f"{name} result.json says the run started on another day: {result['started']!r}")
    updated = started
    try:
        with open(os.path.join(run_dir, "summary.md"), encoding="utf-8", errors="replace") as f:
            m = RUNNER_UPDATED.search(f.read())
        updated = later(started, m.group(1)) if m else started
    except (FileNotFoundError, ValueError):
        pass
    return result, utc(started), utc(updated)


def collect_atom(atom_dir):
    """A night's ATOM run from the result.json and summary.md in atom_dir; None before its first cell."""
    read = read_runner_result(atom_dir, "ATOM")
    if read is None:
        return None
    result, started, updated = read
    if not isinstance(result.get("cells"), list):
        raise ParseError("ATOM result.json has no cells")
    cells = [atom_cell(r) for r in result["cells"]]
    return {"date": os.path.basename(os.path.normpath(atom_dir)), "started": started, "updated": updated,
            "commit": clean_note(result.get("commit")), "image": dash(result.get("image")),
            "counts": runner_counts(cells), "total": len(cells), "cells": cells}


def collect_aiter(aiter_dir):
    """A night's AITER run from the result.json and summary.md in aiter_dir; None before its first case."""
    read = read_runner_result(aiter_dir, "AITER")
    if read is None:
        return None
    result, started, updated = read
    if not isinstance(result.get("cases"), list):
        raise ParseError("AITER result.json has no cases")
    cells = [aiter_cell(r) for r in result["cases"]]
    aiter = result.get("aiter") if isinstance(result.get("aiter"), dict) else {}
    sha = str(aiter.get("sha") or "")
    repo = GITHUB_REPO.fullmatch(str(aiter.get("repo") or ""))
    return {"date": os.path.basename(os.path.normpath(aiter_dir)), "started": started, "updated": updated,
            "commit": clean_note(f"{sha[:10]} {aiter.get('subject') or ''}") if sha else None,
            "sha": sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None, "repo": repo.group(1) if repo else None,
            "ref": dash(aiter.get("ref")), "image": dash(result.get("image")),
            "router_image": dash(result.get("router_image")), "images_from": dash(result.get("images_from")),
            "harness": clean_note(result.get("harness")), "build_note": clean_note(result.get("build_note")),
            "counts": runner_counts(cells), "total": len(cells), "cells": cells}


def collect_run(run_dir):
    """The JSON document of one night: the matrix run in run_dir, and the ATOM and
    AITER runs in atomesh/<date>/ and aiter/<date>/ next to it."""
    date = os.path.basename(os.path.normpath(run_dir))
    if not NIGHTLY.fullmatch(date):
        raise ParseError("not a nightly run directory (YYYY-MM-DD)")
    runs = os.path.dirname(os.path.normpath(run_dir))
    atom = collect_atom(os.path.join(runs, ATOM_DIR, date))
    aiter = collect_aiter(os.path.join(runs, AITER_DIR, date))
    after = [x["updated"] for x in (atom, aiter) if x]
    try:
        with open(os.path.join(run_dir, "summary.md"), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except FileNotFoundError:
        if not after:
            raise ParseError("no summary.md yet")
        return {"schema_version": SCHEMA_VERSION, "generated_at": max(after), "run": None,
                "counts": {k: 0 for k in COUNT_KEYS}, "total": 0, "models": [], "layouts": [], "cells": [],
                "atom": atom, "aiter": aiter}
    bullets, tables = sections(text)
    run, tally = parse_header(bullets)
    if not bullets[0].startswith((f"Ran from {date} ", f"Started {date} ")):
        raise ParseError(f"summary.md says the run started on another day: {bullets[0]!r}")
    run = {"date": date, **run}
    grid = next((rows for title, rows in tables.items() if title.startswith("Accuracy")), None)
    if not grid or grid[0][:1] != ["Model"]:
        raise ParseError("summary.md has no accuracy table")
    layouts = grid[0][1:]

    minutes = {}
    attempts_table = tables.get("Attempts") or []
    if attempts_table:
        head = attempts_table[0]
        try:
            ci, ti, mi = head.index("Cell"), head.index("Try"), head.index("Minutes")
        except ValueError:
            raise ParseError("the Attempts table has no Cell, Try or Minutes column")
        for row in attempts_table[1:]:
            if len(row) == len(head) and row[ti].isdigit():
                minutes[(row[ci], int(row[ti]))] = int(row[mi]) if row[mi].isdigit() else None

    tries_of, prefix = {}, {}
    for row in read_results(os.path.join(run_dir, "results.tsv")):
        if row["id"].endswith("_bench"):
            continue
        label = layout_label(row["layout"])
        a = attempt_of(row, minutes.get((f"{row['model']} {label}", int(row["attempt"]))))
        tries_of.setdefault((row["model"], label), {})[a["try"]] = (row["id"], a)
        prefix.setdefault(row["model"], row["id"].split("_")[0])

    over = run["state"] != "in_progress"
    models, cells, seen = [], [], set()
    for row in grid[1:]:
        if len(row) != len(grid[0]):
            raise ParseError(f"accuracy row {row[:1]} has {len(row)} columns, not {len(grid[0])}")
        model = row[0]
        models.append(model)
        for layout, text in zip(layouts, row[1:]):
            if not text:
                continue
            if (model, layout) in seen:
                raise ParseError(f"{model} {layout} is in the accuracy table twice")
            seen.add((model, layout))
            verdict, cls, score, tries, job, detail = parse_cell(text, over)
            mine = [tries_of[(model, layout)][k] for k in sorted(tries_of.get((model, layout), {}))]
            attempts = [a for _, a in mine]
            last = attempts[-1] if attempts else {}
            if mine:
                rid = mine[0][0]
            elif model in prefix:
                rid = f"{prefix[model]}_{layout.lower().replace(' ', '-')}"
            else:
                rid = None
            if last.get("score") is not None and verdict in ("PASS", "FAIL", "XFAIL"):
                score = last["score"]
            if tries is None:
                tries = len(attempts) if attempts else (1 if verdict in ("PASS", "FAIL", "XFAIL") else 0)
            cells.append({"id": rid, "model": model, "layout": layout, "verdict": verdict, "class": cls,
                          "score": score, "tries": tries, "job": job or last.get("job"), "detail": detail,
                          "note": next((a["note"] for a in reversed(attempts) if a["note"]), None)
                          if verdict in ("FAIL", "XFAIL") else None,
                          "attempts": attempts})

    counts = {k: 0 for k in COUNT_KEYS}
    for c in cells:
        counts[COUNT_KEYS[VERDICTS.index(c["verdict"])]] += 1
    expect = {"pass": tally.get("pass"), "fail": tally.get("fail"), "xfail": tally.get("xfail", 0),
              "running": tally.get("running", 0), "left": tally.get("left", 0) + tally.get("skipped", 0)}
    got = dict(counts, left=counts["queued"] + counts["not_run"])
    wrong = [k for k, v in expect.items() if v is not None and got[k] != v]
    if "total" in tally and tally["total"] != len(cells):
        wrong.append("total")
    if wrong:
        raise ParseError(f"the accuracy table doesn't match the Accuracy line ({', '.join(wrong)})")
    return {"schema_version": SCHEMA_VERSION, "generated_at": max([run["updated"], *after]), "run": run,
            "counts": counts, "total": len(cells), "models": models, "layouts": layouts, "cells": cells,
            "atom": atom, "aiter": aiter}


def brief(c):
    """A cell's result in index.json: its verdict, then the score or class, then the tries."""
    if c["verdict"] == "PASS":
        text = "PASS" + (f" {c['score']:.4f}" if c["score"] is not None else "")
    elif c["verdict"] in ("FAIL", "XFAIL"):
        text = f"{c['verdict']} {c['class'] or '-'}"
    elif c["verdict"] == "RUNNING" and c["job"]:
        text = f"RUNNING job {c['job']}"
    else:
        text = c["verdict"]
    return text + (f" ({c['tries']} tries)" if c["tries"] > 1 else "")


def atom_brief(c):
    """An ATOM cell's result in index.json: its verdict, then its flexible-extract score."""
    return c["verdict"] + (f" {c['flexible']:.4f}" if c["flexible"] is not None else "")


def aiter_brief(c):
    """An AITER case's result in index.json: its verdict, then the score the harness judged."""
    return c["verdict"] + (f" {c['score']:.4f}" if c["score"] is not None else "")


def night_date(doc):
    return (doc["run"] or doc["atom"] or doc.get("aiter"))["date"]


def index_of(docs):
    """history/index.json for the history documents, newest first. A night without
    the matrix run has null for its fields and no cells."""
    nights = []
    for i, doc in enumerate(docs):
        r, a = doc["run"] or {}, doc.get("atom")
        night = {"date": night_date(doc), "state": r.get("state"), "started": r.get("started"),
                 "updated": r.get("updated"), "vllm_version": r.get("vllm_version"), "code": r.get("code"),
                 "total": doc["total"], "counts": doc["counts"]}
        if i < STRIP_NIGHTS:
            night["cells"] = {f"{c['model']}|{c['layout']}": brief(c) for c in doc["cells"]}
        for part, x, brief_of in (("atom", a, atom_brief), ("aiter", doc.get("aiter"), aiter_brief)):
            night[part] = {"total": x["total"], "counts": x["counts"]} if x else None
            if x and i < STRIP_NIGHTS:
                night[part]["cells"] = {c["case"]: brief_of(c) for c in x["cells"]}
        nights.append(night)
    return {"schema_version": SCHEMA_VERSION, "generated_at": docs[0]["generated_at"] if docs else None,
            "nights": nights}


def dump(doc):
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def write(path, text):
    """Write text to path unless it holds it already; whether it changed."""
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return False
    except FileNotFoundError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    return True


def history_dates(out):
    d = os.path.join(out, "history")
    return sorted((f[:-5] for f in os.listdir(d) if NIGHTLY.fullmatch(f[:-5]) and f.endswith(".json")),
                  reverse=True) if os.path.isdir(d) else []


def collect(run_dirs, out):
    """Write the documents of run_dirs into out, then prune and rebuild the index and
    latest.json; the paths written and the runs skipped, with why."""
    wrote, skipped = [], []
    for run_dir in run_dirs:
        try:
            doc = collect_run(run_dir)
            problems = check_doc(doc)
            if problems:
                raise ParseError("; ".join(problems))
        except (ParseError, OSError) as e:
            skipped.append((run_dir, str(e)))
            continue
        path = os.path.join(out, "history", f"{night_date(doc)}.json")
        if write(path, dump(doc)):
            wrote.append(path)
    dates = history_dates(out)
    if dates:
        cutoff = f"{datetime.strptime(dates[0], '%Y-%m-%d') - timedelta(days=KEEP_DAYS):%Y-%m-%d}"
        for d in [d for d in dates if d < cutoff]:
            os.remove(os.path.join(out, "history", f"{d}.json"))
            wrote.append(os.path.join(out, "history", f"{d}.json (deleted)"))
        dates = [d for d in dates if d >= cutoff]
        docs = []
        for d in dates:
            with open(os.path.join(out, "history", f"{d}.json"), encoding="utf-8") as f:
                docs.append(json.load(f))
        for path, text in ((os.path.join(out, "history", "index.json"), dump(index_of(docs))),
                           (os.path.join(out, "latest.json"), dump(docs[0]))):
            if write(path, text):
                wrote.append(path)
    return wrote, skipped


def check_runner(x, part, name):
    """What's wrong with a night's ATOM or AITER run, x, which is the document's part."""
    if not isinstance(x, dict):
        return [f"{part} is not an object"]
    p = []
    if not NIGHTLY.fullmatch(str(x.get("date"))):
        p.append(f"{part}.date {x.get('date')!r} is not YYYY-MM-DD")
    cells = x.get("cells")
    if not isinstance(cells, list):
        return p + [f"{part}.cells is not a list"]
    counts, seen = {k: 0 for k in RUNNER_COUNT_KEYS}, set()
    for c in cells:
        if not isinstance(c, dict) or not isinstance(c.get("case"), str):
            p.append(f"{name} cell {c!r} has no case")
            continue
        label = f"{name} {c['case']}"
        if c.get("verdict") not in RUNNER_VERDICTS:
            p.append(f"{label}: verdict {c.get('verdict')!r} is not one of {', '.join(RUNNER_VERDICTS)}")
            continue
        counts[RUNNER_COUNT_KEYS[RUNNER_VERDICTS.index(c["verdict"])]] += 1
        if c["case"] in seen:
            p.append(f"{label} is listed twice")
        seen.add(c["case"])
        for k in ("score", "strict", "flexible", "threshold"):
            if c.get(k) is not None and not isinstance(c[k], (int, float)):
                p.append(f"{label}: {k} {c[k]!r} is not a number")
    if x.get("counts") != counts:
        p.append(f"{part}.counts {x.get('counts')} don't match the cells {counts}")
    if x.get("total") != len(cells):
        p.append(f"{part}.total {x.get('total')} is not the {len(cells)} cells")
    return p


def check_doc(doc):
    """What's wrong with one night's document."""
    p = []
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        return [f"schema_version is not {SCHEMA_VERSION}"]
    run, atom, aiter = doc.get("run"), doc.get("atom"), doc.get("aiter")
    if run is None and atom is None and aiter is None:
        return ["run, atom and aiter are all null"]
    if run is not None:
        run = run if isinstance(run, dict) else {}
        if not NIGHTLY.fullmatch(str(run.get("date"))):
            p.append(f"run.date {run.get('date')!r} is not YYYY-MM-DD")
        if run.get("state") not in STATES:
            p.append(f"run.state {run.get('state')!r} is not one of {', '.join(STATES)}")
    if atom is not None:
        p += check_runner(atom, "atom", "ATOM")
    if aiter is not None:
        p += check_runner(aiter, "aiter", "AITER")
    cells = doc.get("cells")
    if not isinstance(cells, list):
        return p + ["cells is not a list"]
    if run is None and cells:
        p.append("run is null, but there are cells")
    models, layouts = doc.get("models") or [], doc.get("layouts") or []
    counts, seen = {k: 0 for k in COUNT_KEYS}, set()
    for c in cells:
        if not isinstance(c, dict):
            p.append(f"cell {c!r} is not an object")
            continue
        name = f"{c.get('model')} {c.get('layout')}"
        if c.get("verdict") not in VERDICTS:
            p.append(f"{name}: verdict {c.get('verdict')!r} is not one of {', '.join(VERDICTS)}")
            continue
        counts[COUNT_KEYS[VERDICTS.index(c["verdict"])]] += 1
        if (c.get("model"), c.get("layout")) in seen:
            p.append(f"{name} is listed twice")
        seen.add((c.get("model"), c.get("layout")))
        if c.get("model") not in models or c.get("layout") not in layouts:
            p.append(f"{name}: the model or layout is not in models and layouts, so the grid can't show it")
        if not isinstance(c.get("tries"), int) or c["tries"] < 0:
            p.append(f"{name}: tries is not a count")
        if c.get("score") is not None and not isinstance(c["score"], (int, float)):
            p.append(f"{name}: score {c['score']!r} is not a number")
        for a in c.get("attempts") or []:
            if a.get("verdict") not in ATTEMPT_VERDICTS:
                p.append(f"{name} try {a.get('try')}: verdict {a.get('verdict')!r} is not one of "
                         f"{', '.join(ATTEMPT_VERDICTS)}")
    if doc.get("counts") != counts:
        p.append(f"counts {doc.get('counts')} don't match the cells {counts}")
    if doc.get("total") != len(cells):
        p.append(f"total {doc.get('total')} is not the {len(cells)} cells")
    return p


def check_index(index, dates):
    p = []
    if not isinstance(index, dict) or index.get("schema_version") != SCHEMA_VERSION:
        return [f"schema_version is not {SCHEMA_VERSION}"]
    nights = index.get("nights")
    if not isinstance(nights, list):
        return ["nights is not a list"]
    listed = [n.get("date") for n in nights]
    if listed != dates:
        p.append(f"nights {listed} are not the history files {dates}, newest first")
    for n in nights:
        counts = n.get("counts") or {}
        if set(counts) != set(COUNT_KEYS) or sum(counts.values()) != n.get("total"):
            p.append(f"{n.get('date')}: counts {counts} don't add up to total {n.get('total')}")
        if n.get("state") not in STATES and not (n.get("state") is None and (n.get("atom") or n.get("aiter"))):
            p.append(f"{n.get('date')}: state {n.get('state')!r} is not one of {', '.join(STATES)}")
        for k, v in (n.get("cells") or {}).items():
            if str(v).split(" ")[0] not in VERDICTS:
                p.append(f"{n.get('date')} {k}: {v!r} doesn't start with a verdict")
        for part, name in (("atom", "ATOM"), ("aiter", "AITER")):
            x = n.get(part)
            if x is None:
                continue
            if not isinstance(x, dict):
                p.append(f"{n.get('date')}: {part} is not an object")
                continue
            counts = x.get("counts") or {}
            if set(counts) != set(RUNNER_COUNT_KEYS) or sum(counts.values()) != x.get("total"):
                p.append(f"{n.get('date')}: {part}.counts {counts} don't add up to {part}.total {x.get('total')}")
            for k, v in (x.get("cells") or {}).items():
                if str(v).split(" ")[0] not in RUNNER_VERDICTS:
                    p.append(f"{n.get('date')} {name} {k}: {v!r} doesn't start with a verdict")
    return p


def check_dir(out):
    """What's wrong with a data directory, as collect() writes it."""
    p, docs = [], {}

    def load(rel):
        path = os.path.join(out, rel)
        size = os.path.getsize(path)
        if size > MAX_BYTES:
            p.append(f"{rel} is {size} bytes, over {MAX_BYTES}")
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except ValueError as e:
            p.append(f"{rel} is not JSON: {e}")
            return None

    if not os.path.isdir(out):
        return [f"{out} is not a directory"]
    for rel in sorted(os.listdir(out)):
        if rel not in ("latest.json", "history"):
            p.append(f"{rel} doesn't belong here")
    hist = os.path.join(out, "history")
    for f in sorted(os.listdir(hist)) if os.path.isdir(hist) else []:
        if f == "index.json":
            continue
        if not (f.endswith(".json") and NIGHTLY.fullmatch(f[:-5])):
            p.append(f"history/{f} doesn't belong here")
            continue
        doc = load(f"history/{f}")
        if doc is not None:
            docs[f[:-5]] = doc
            p += [f"history/{f}: {x}" for x in check_doc(doc)]
            for part in ("run", "atom", "aiter"):
                d = doc.get(part) if isinstance(doc, dict) else None
                if isinstance(d, dict) and d.get("date") != f[:-5]:
                    p.append(f"history/{f}: {part}.date is {d.get('date')!r}")
    dates = sorted(docs, reverse=True)
    if not dates:
        return p + ["no history/<date>.json"]
    for rel in ("history/index.json", "latest.json"):
        if not os.path.exists(os.path.join(out, rel)):
            p.append(f"{rel} is missing")
    if os.path.exists(os.path.join(out, "history", "index.json")):
        index = load("history/index.json")
        if index is not None:
            p += [f"history/index.json: {x}" for x in check_index(index, dates)]
    if os.path.exists(os.path.join(out, "latest.json")):
        latest = load("latest.json")
        if latest is not None and latest != docs[dates[0]]:
            p.append(f"latest.json is not history/{dates[0]}.json")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="the data directory, data/crusoe-vllm-di-nightly of the dashboard")
    ap.add_argument("--check", metavar="DIR", help="validate DIR and write nothing")
    ap.add_argument("runs", nargs="*", metavar="RUN_DIR",
                    help="nightly run directories, named YYYY-MM-DD, with ATOM's in atomesh/ and AITER's"
                         " in aiter/ next to them")
    args = ap.parse_args(argv)
    if args.check:
        problems = check_dir(args.check)
        for x in problems:
            print(f"{args.check}: {x}", file=sys.stderr)
        return 1 if problems else 0
    if not args.out or not args.runs:
        ap.error("give --out and at least one RUN_DIR, or --check")
    wrote, skipped = collect(args.runs, args.out)
    for path in wrote:
        print(f"wrote {os.path.relpath(path, args.out)}")
    for run_dir, why in skipped:
        print(f"skipped {run_dir}: {why}", file=sys.stderr)
    return 1 if any(why != "no summary.md yet" for _, why in skipped) else 0


if __name__ == "__main__":
    sys.exit(main())
