#!/bin/bash
# install-cron.sh: add the nightly matrix run to this user's crontab at 01:37 IST
# (20:07 UTC, so this host's clock must be on UTC), and dashboard/publish.sh at 23
# minutes past every hour. Other crontab entries stay, and an entry whose script
# the crontab already runs is left as it is.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
nightly="${here}/nightly.sh"
publish="$(cd "${here}/../dashboard" && pwd)/publish.sh"
work="${MX_WORK:-${HOME}/work/dist-inf-work}"
for script in "${nightly}" "${publish}"; do
    [[ -x "${script}" ]] || { echo "${script} is not executable" >&2; exit 1; }
done
[[ "$(date +%z)" == +0000 ]] || { echo "this host's clock is on $(date +%Z), not UTC; 20:07 would not be 01:37 IST" >&2; exit 1; }
mkdir -p "${work}/runs"

# Adds cron line $2 unless the crontab already runs script $1.
add() {
    local current
    current="$(crontab -l 2>/dev/null || true)"
    if grep -qF "$1" <<< "${current}"; then
        echo "already installed:"
        grep -F "$1" <<< "${current}"
        return
    fi
    { [[ -z "${current}" ]] || printf '%s\n' "${current}"; echo "$2"; } | crontab -
    echo "installed: $2"
}

add "${nightly}" "7 20 * * * ${nightly} --scheduled >> ${work}/runs/cron.log 2>&1"
add "${publish}" "23 * * * * ${publish} ${work}/runs >> ${work}/runs/publish.log 2>&1"
