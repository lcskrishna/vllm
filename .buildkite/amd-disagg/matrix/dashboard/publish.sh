#!/bin/bash
# publish.sh [--dry-run] [--backfill] RUNS_DIR: put the nightlies' accuracy results
# on the Crusoe-vLLM-DI-nightly tab of AI-Frameworks-Dashboard's DI CI page. cron
# runs it every hour and nightly.sh once more when a run ends.
#
# collect.py turns the two newest nights (all of them with --backfill) into
# data/crusoe-vllm-di-nightly/ of a sparse, blobless clone of the dashboard, which
# is committed and pushed straight to its main. A night is a YYYY-MM-DD directory
# in RUNS_DIR, RUNS_DIR/atomesh (the ATOM nightly's) or RUNS_DIR/aiter (the AITER
# nightly's), or in more than one of them.
# Only that folder is ever staged, nothing from the dashboard repo runs here, and
# a publish that changes nothing makes no commit. A rejected push is redone on top
# of the new main, 3 tries in all. --dry-run prints the change and pushes nothing.
#
# MX_DASH_REPO (git@github-emu:AMD-ROCm-Internal/AI-Frameworks-Dashboard.git),
# MX_DASH_BRANCH (main) and MX_DASH_CLONE (~/work/dist-inf-work/dashboard-publish)
# say where it goes. Commits use the clone's user.name and user.email, which
# MX_DASH_NAME and MX_DASH_EMAIL set when the clone is made. A failed push is
# tried again after MX_DASH_RETRY_S (20) seconds, then twice that.
set -euo pipefail

DIR=data/crusoe-vllm-di-nightly

say() { echo "$(TZ=Asia/Kolkata date '+%F %T') publish: $*"; }

# Paths staged in clone $1 outside $DIR; fails if there are any.
check_staged() {
    local outside
    outside="$(git -C "$1" diff --cached --name-only | grep -v "^${DIR}/" || true)"
    [[ -z "${outside}" ]] || { echo "${outside}"; return 1; }
}

main() {
    local dry=0 backfill=0
    while [[ "${1:-}" == --* ]]; do
        case "$1" in
            --dry-run) dry=1 ;;
            --backfill) backfill=1 ;;
            *) echo "unknown option $1" >&2; exit 2 ;;
        esac
        shift
    done
    [[ $# == 1 && -d "$1" ]] || { echo "usage: publish.sh [--dry-run] [--backfill] RUNS_DIR" >&2; exit 2; }
    local runs here repo branch clone
    runs="$(cd "$1" && pwd)"
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    repo="${MX_DASH_REPO:-git@github-emu:AMD-ROCm-Internal/AI-Frameworks-Dashboard.git}"
    branch="${MX_DASH_BRANCH:-main}"
    clone="${MX_DASH_CLONE:-${HOME}/work/dist-inf-work/dashboard-publish}"
    export GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o ConnectTimeout=20}"

    local -a nights
    local night
    while read -r night; do
        nights+=("${runs}/${night}")
    done < <(find "${runs}" "${runs}/atomesh" "${runs}/aiter" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended \
        -regex '.*/[0-9]{4}-[0-9]{2}-[0-9]{2}' -printf '%f\n' 2> /dev/null | sort -u)
    (( backfill || ${#nights[@]} <= 2 )) || nights=("${nights[@]: -2}")
    (( ${#nights[@]} )) || { say "no nightly run directories in ${runs}"; exit 0; }

    mkdir -p "$(dirname "${clone}")"
    exec 9>> "${clone}.lock"
    flock -w 600 9 || { say "another publish has held ${clone}.lock for 10 minutes; exiting"; exit 1; }

    if [[ ! -d "${clone}/.git" ]]; then
        say "cloning ${repo} (${DIR} only) into ${clone}"
        rm -rf "${clone}.new"
        timeout 10m git clone -q --depth 1 --filter=blob:none --sparse --branch "${branch}" "${repo}" "${clone}.new"
        git -C "${clone}.new" sparse-checkout init --cone
        timeout 10m git -C "${clone}.new" sparse-checkout set "${DIR}"
        [[ -z "${MX_DASH_NAME:-}" ]] || git -C "${clone}.new" config user.name "${MX_DASH_NAME}"
        [[ -z "${MX_DASH_EMAIL:-}" ]] || git -C "${clone}.new" config user.email "${MX_DASH_EMAIL}"
        mv "${clone}.new" "${clone}"
    fi

    local try rc=0 out msg outside
    for try in 1 2 3; do
        timeout 5m git -C "${clone}" fetch -q --depth 1 origin "${branch}"
        git -C "${clone}" reset -q --hard FETCH_HEAD
        git -C "${clone}" clean -qfdx -- "${DIR}"
        out="$(python3 "${here}/collect.py" --out "${clone}/${DIR}" "${nights[@]}" 2>&1)" || rc=1
        [[ -z "${out}" ]] || sed 's/^/  /' <<< "${out}"
        if ! python3 "${here}/collect.py" --check "${clone}/${DIR}"; then
            say "the collected data doesn't validate; nothing published"
            exit 1
        fi
        git -C "${clone}" add -A -- "${DIR}"
        if ! outside="$(check_staged "${clone}")"; then
            say "refusing to commit files outside ${DIR}:"
            echo "${outside}"
            exit 1
        fi
        if git -C "${clone}" diff --cached --quiet; then
            say "nothing changed since the last publish"
            exit "${rc}"
        fi
        if (( dry )); then
            git -C "${clone}" --no-pager diff --cached --stat
            git -C "${clone}" --no-pager diff --cached
            git -C "${clone}" reset -q --hard HEAD
            say "dry run: nothing committed or pushed"
            exit "${rc}"
        fi
        git -C "${clone}" config user.email > /dev/null \
            || { say "set user.name and user.email in ${clone}, or MX_DASH_NAME and MX_DASH_EMAIL when it is made"; exit 1; }
        msg="$(python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); r, a, b = d["run"], d.get("atom"), d.get("aiter")
parts = ["%s %d/%d passed" % (r["state"], d["counts"]["pass"], d["total"])] if r else []
parts += ["ATOM %d/%d passed" % (a["counts"]["pass"], a["total"])] if a else []
parts += ["AITER %d/%d passed" % (b["counts"]["pass"], b["total"])] if b else []
print((r or a or b)["date"], ", ".join(parts))' "${clone}/${DIR}/latest.json")"
        (( ! backfill )) || msg="backfill of ${#nights[@]} nightlies, through ${msg}"
        git -C "${clone}" commit -q -m "data: crusoe-vllm-di-nightly ${msg}"
        if timeout 5m git -C "${clone}" push -q origin "HEAD:${branch}"; then
            say "pushed $(git -C "${clone}" rev-parse --short HEAD) to ${branch}: ${msg}"
            exit "${rc}"
        fi
        say "push ${try} of 3 failed"
        (( try == 3 )) || sleep $(( try * ${MX_DASH_RETRY_S:-20} ))
    done
    say "gave up; the next publish will try again"
    exit 1
}

[[ "${BASH_SOURCE[0]}" != "$0" ]] || main "$@"
