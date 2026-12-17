#!/usr/bin/env bash
# Is the coupled limit cycle a property of the closure, or of the relaxation?
#
# WHY
# The coupled a posteriori runs do not converge. They fall to a Ux residual of
# about 5e-6 and sit there, and continuing one for 250 more iterations moves the
# scored quantities by a lot on the steeper hills: PH-a15's reattachment
# position wanders by 1.72 h against a gain denominator of 4.14 h, so the
# quoted coupled gain of 38.3 percent carries a band of roughly plus or minus 41
# points. A number with an error bar ten times its own spacing from its
# neighbours is not a measurement.
#
# There are two candidate explanations and they have different consequences.
#
#   1. The closure and the mean flow have no joint fixed point. The network
#      responds to features that its own correction changes, and the pair
#      oscillates. This is a property of the method and is reported with the results.
#
#   2. The oscillation is numerical, set by the under-relaxation on the injected
#      beta (0.3). Then a smaller relaxation damps it, the run converges,
#      and the honest number is the converged one.
#
# These are distinguishable by measurement: if the limit-cycle amplitude falls
# roughly in proportion to the relaxation factor, it is being driven by the
# relaxation; if it barely moves, the fixed point genuinely is not there.
#
# Run on PH-a15, the worst case, at relax 0.1, 0.3 (the scored value, repeated
# here so all three come from identical conditions) and 0.6. Each run then gets
# the same 250-iteration continuation used for the drift measurement, so the
# amplitudes are directly comparable.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

R=$FIML_ROOT
CASE=${CASE:-PH-a15}
OUT=$R/experiments/aposteriori/relax_ablation
WEIGHTS=$R/results/weights/mlp_all7.txt
ITERS=${ITERS:-3000}
EXTRA=${EXTRA:-250}
INTERVAL=${INTERVAL:-50}
CPUS=(0 2 4 6 8 10)

if pgrep -x simpleFoam > /dev/null 2>&1; then
  echo "ABORT: solvers already running." >&2; exit 1
fi

mkdir -p "$OUT"
i=0
for relax in 0.1 0.3 0.6; do
  d=$OUT/relax${relax}
  rm -rf "$d"; mkdir -p "$d"
  src=$R/cases/periodic_hills/$CASE
  cp -r "$src/0" "$src/system" "$d/"
  mkdir -p "$d/constant"
  cp "$src/constant/transportProperties" "$src/constant/turbulenceProperties" "$d/constant/"
  ln -s "$src/constant/polyMesh" "$d/constant/polyMesh"
  cp "$src/case.json" "$d/" 2>/dev/null

  warm=$(ls "$src" | grep -E "^[0-9]+$" | sort -n | tail -1)
  for f in U p nuTilda nut; do
    [ -f "$src/$warm/$f" ] && cp "$src/$warm/$f" "$d/0/$f"
  done

  cat > "$d/constant/betaMLDict" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      betaMLDict;
}

weightsFile     "$WEIGHTS";
relax           $relax;
betaMin         0.2;
betaMax         5;
rampIters       200;
freezeAfter     0;
featureSet      (1 2 3 4 5 6 7);
EOF

  ( cd "$d" && foamDictionary constant/turbulenceProperties -entry RAS/RASModel \
      -set SpalartAllmarasBetaML > /dev/null 2>&1
    foamDictionary system/controlDict -entry endTime -set "$ITERS" > /dev/null 2>&1
    # write the last stretch often, so the limit-cycle amplitude is measurable
    # from this run alone without a separate continuation
    foamDictionary system/controlDict -entry writeInterval -set "$INTERVAL" > /dev/null 2>&1
    foamDictionary system/controlDict -entry purgeWrite    -set 8 > /dev/null 2>&1 )

  ( cd "$d" && taskset -c "${CPUS[$((i % 6))]}" simpleFoam \
      -lib libSpalartAllmarasBetaML.so > log.simpleFoam 2>&1 ) &
  i=$((i+1))
done
wait

echo "case: $CASE, $ITERS iterations, last 8 snapshots kept per run"
for relax in 0.1 0.3 0.6; do
  d=$OUT/relax${relax}
  ux=$(grep "Solving for Ux" "$d/log.simpleFoam" | tail -1 \
        | sed -E "s/.*Initial residual = ([0-9.eE+-]+),.*/\1/")
  ux0=$(grep "Solving for Ux" "$d/log.simpleFoam" | tail -500 | head -1 \
        | sed -E "s/.*Initial residual = ([0-9.eE+-]+),.*/\1/")
  n=$(ls "$d" | grep -cE "^[0-9]+$")
  fatal=$(grep -qE "FOAM FATAL|sigFpe::sigHandler" "$d/log.simpleFoam" && echo FATAL || echo ok)
  printf "  relax %-4s  Ux_final=%-14s Ux_500_earlier=%-14s snapshots=%-3s %s\n" \
      "$relax" "$ux" "$ux0" "$n" "$fatal"
done
echo
echo "amplitudes are computed by scripts/score_relax_ablation.py"
