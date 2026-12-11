#!/usr/bin/env bash
#
# Tensor readout test: dipole and polarisability models (tensor_readout and
# site_bond blocks, src/tensor_methods.f90 and src/turbogap_tensor.f90) against
# an independent evaluation of the same formulas in Python.
#
# No trained model or downloaded data is needed. gen.py writes a 12-atom C/O
# cell and two models with RANDOM sparse sets and weights; the numbers mean
# nothing physically, but every term of the model contributes. ref.py evaluates
# the formulas with numpy, taking the SOAP vectors from an ordinary energy run
# of the same descriptor (write_soap), so the test also checks that the tensor
# code path builds the same SOAP vectors as the energy code path.
#
# Environment:
#   TURBOGAP_BIN      binary under test (default: <repo>/bin/turbogap)
#   TURBOGAP_PYTHON   python with numpy (default: python3)
#   TURBOGAP_RANKS    MPI ranks for the tensor runs (default: 3)
#   TURBOGAP_TENSOR_TOL  relative tolerance (default: 1e-10)
#   TURBOGAP_KEEP     keep the staging directory for inspection
#
# Usage: run.sh

set -u

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)

BIN=${TURBOGAP_BIN:-$repo/bin/turbogap}
PY=${TURBOGAP_PYTHON:-python3}
RANKS=${TURBOGAP_RANKS:-3}
TOL=${TURBOGAP_TENSOR_TOL:-1e-10}
WORK=${TMPDIR:-/tmp}/turbogap_tensor_readout.$$
# shellcheck source=../mpi_oversubscribe.sh
. "$here/../mpi_oversubscribe.sh"

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

[ -x "$BIN" ] || die "binary under test not found or not executable: $BIN"
"$PY" -c 'import numpy' 2>/dev/null || die "$PY has no numpy"

mkdir -p "$WORK" || die "cannot create $WORK"
[ -n "${TURBOGAP_KEEP:-}" ] || trap 'rm -rf "$WORK"' EXIT
cd "$WORK" || die "cannot enter $WORK"
"$PY" "$here/gen.py" || die "gen.py failed"

# run <tag> <ranks>: one single-point run in its own directory
run() {
  mkdir "run_$1" && cp "input_$1" "run_$1/input" && ln -s ../atoms.xyz ../gap "run_$1/" || die "staging $1"
  (cd "run_$1" && OMP_NUM_THREADS=1 mpirun ${MPI_OVERSUBSCRIBE:-} -np "$2" "$BIN" predict > log 2>&1) ||
    die "turbogap failed for $1, see $WORK/run_$1/log (set TURBOGAP_KEEP=1)"
}

# SOAP vectors from the energy code path. Serial: write_soap is serial only.
run energy 1
cp run_energy/soap_1.dat run_energy/soap_2.dat . || die "the energy run wrote no SOAP vectors"

status=0
for tag in dip pol; do
  run "$tag" "$RANKS"
  "$PY" "$here/ref.py" "$tag" > "ref_$tag" || die "ref.py failed for $tag"
  "$PY" - "$tag" "$TOL" <<'PYEOF' || status=1
import re, sys
import numpy as np
tag, tol = sys.argv[1], float(sys.argv[2])
header = open(f'run_{tag}/trajectory_out.xyz').read().split('\n')[1]
key = 'dipole' if tag == 'dip' else 'pol'
m = re.search(key + r'="([^"]*)"', header)
if m is None:
    print(f'FAIL {tag}: no {key}="..." in the header of trajectory_out.xyz'); sys.exit(1)
got = np.array(m.group(1).split(), dtype=float)
want = np.loadtxt(f'ref_{tag}')
err = np.max(np.abs(got - want)) / np.max(np.abs(want))
print(f'{"PASS" if err < tol else "FAIL"} {tag}: max relative difference {err:.2e} (tolerance {tol:.0e})')
sys.exit(0 if err < tol else 1)
PYEOF
done
exit $status
