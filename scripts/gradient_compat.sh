#!/usr/bin/env bash
# Run GRADIENT's test suite with L0 doubles in place of its hand-written tiny models.
#
#   scripts/gradient_compat.sh /path/to/gradient [pytest args...]
#
# Works on a copy of the GRADIENT checkout; the original is not touched. Doubles are built
# from doubler's configs-only fixtures (offline) unless DOUBLER_SOURCE_<NAME> points at a Hub
# repo (see examples/gradient_helpers.py). The tests listed in gradient_known_failures.txt
# assume GRADIENT's own tiny models' layout and are deselected; KNOWN=0 runs them too.
set -euo pipefail

GRADIENT=${1:?usage: gradient_compat.sh /path/to/gradient [pytest args]}
shift || true
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

cp -r "$GRADIENT" "$WORK/gradient"
mv "$WORK/gradient/tests/helpers.py" "$WORK/gradient/tests/helpers_original.py"
cp "$HERE/examples/gradient_helpers.py" "$WORK/gradient/tests/helpers.py"

export DOUBLER_FIXTURES="${DOUBLER_FIXTURES:-$HERE/tests/fixtures}"
export DOUBLER_CACHE="${DOUBLER_CACHE:-$WORK/doubles}"
KNOWN_ARGS=()
if [ "${KNOWN:-1}" != "0" ]; then
  while IFS= read -r line; do
    case "$line" in ""|\#*) continue ;; esac
    KNOWN_ARGS+=(--deselect "$line")
  done < "$HERE/scripts/gradient_known_failures.txt"
  echo "gradient_compat: deselecting $(( ${#KNOWN_ARGS[@]} / 2 )) known layout-specific tests (KNOWN=0 runs them)"
fi
cd "$WORK/gradient"
python -m pytest -p no:cacheprovider "${KNOWN_ARGS[@]}" "$@"
