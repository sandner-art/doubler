#!/usr/bin/env bash
# Run GRADIENT's test suite with L0 doubles in place of its hand-written tiny models.
#
#   scripts/gradient_compat.sh /path/to/gradient [pytest args...]
#
# Works on a copy of the GRADIENT checkout; the original is not touched. Doubles are built
# from doubler's configs-only fixtures (offline) unless DOUBLER_SOURCE_<NAME> points at a Hub
# repo (see examples/gradient_helpers.py).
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
cd "$WORK/gradient"
python -m pytest -p no:cacheprovider "$@"
