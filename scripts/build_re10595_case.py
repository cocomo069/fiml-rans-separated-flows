#!/usr/bin/env python3
"""Build PH-Re10595: the same alpha = 1.0 hill geometry at Reynolds number 10595.

The viscosity is not inferred. The dataset's own `constant/transportProperties`
ships it as a commented-out alternative:

    //nu              nu [ 0 2 -1 0 0 0 0 ] 2.642756e-06;
    nu              nu [ 0 2 -1 0 0 0 0 ] 5e-06;

2.642756e-06 is the value that takes the same geometry and the same bulk velocity
constraint from Reynolds 5600 to Reynolds 10595 (computed independently as
5e-6 * 5599/10595 = 2.642284e-06, agreeing to 0.018 percent). Using the dataset's
own number rather than a derived one keeps this case consistent with the family.

The same file also documents the velocity scale: "Ubar is the volume averaged
velocity. To convert to the bulk velocity at the inlet patch divide Ubar by
0.7210". That gives 0.020188 / 0.7210 = 0.028000, against 0.028049 measured by
integrating the reference field, which confirms the Reynolds number of the base
case is 5600 as published.

Reference data for this case is NOT the shipped UDNS. It is the long-time-averaged
large eddy simulation hosted by the NASA Turbulence Modeling Resource, on its own
196 by 128 structured grid, so unlike every other case in this study it has to be
interpolated onto the RANS mesh. That interpolation is done separately and its
error is reported, since it is the one place in the project where the observation
operator is not the identity.
"""

import argparse
import json
import os
import re
import shutil

NU_RE10595 = 2.642756e-06     # from the dataset's own commented entry
RE_NOMINAL = 10595


def replace_nu(path, nu):
    """Rewrite the nu entry, anchored on a line whose first token is `nu`.

    Deliberately line anchored. A whole-file regular expression for `nu` matches
    inside the GNU licence banner these files carry, and also matches the
    commented-out alternative viscosity, either of which silently yields the wrong
    number with no error. That exact failure happened once already.
    """
    lines = open(path).read().splitlines()
    out, done = [], False
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("//") and re.match(r"nu\s", stripped):
            indent = line[:len(line) - len(line.lstrip())]
            out.append("%snu              [0 2 -1 0 0 0 0] %.9g;" % (indent, nu))
            done = True
        else:
            out.append(line)
    if not done:
        raise RuntimeError("no uncommented nu entry found in %s" % path)
    open(path, "w").write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser(
        "~/fiml/cases/periodic_hills/PH-a10"))
    ap.add_argument("--dst", default=os.path.expanduser(
        "~/fiml/cases/periodic_hills/PH-Re10595"))
    ap.add_argument("--nu", type=float, default=NU_RE10595)
    args = ap.parse_args()

    if os.path.exists(args.dst):
        shutil.rmtree(args.dst)

    # copy the case but not its solution times, and not the Reynolds 5600 reference
    os.makedirs(args.dst)
    for sub in ("0", "system", "constant"):
        shutil.copytree(os.path.join(args.src, sub), os.path.join(args.dst, sub))
    shutil.copy2(os.path.join(args.src, "case.json"), os.path.join(args.dst, "case.json"))

    replace_nu(os.path.join(args.dst, "constant", "transportProperties"), args.nu)

    meta = json.load(open(os.path.join(args.dst, "case.json")))
    meta["nu"] = args.nu
    meta["Re_nominal"] = RE_NOMINAL
    meta["reference"] = ("NASA TMR periodic hill LES at Re 10595, 196x128 grid, "
                         "requires interpolation onto the RANS mesh")
    meta["source"] = "PH-a10 geometry with the dataset's own alternative viscosity"
    json.dump(meta, open(os.path.join(args.dst, "case.json"), "w"), indent=2)

    # verify
    txt = open(os.path.join(args.dst, "constant", "transportProperties")).read()
    got = [l for l in txt.splitlines()
           if l.strip().startswith("nu") and not l.strip().startswith("//")]
    print("built %s" % args.dst)
    print("  nu entry: %s" % got[0].strip())
    print("  Reynolds number, nominal: %d" % RE_NOMINAL)
    print("  implied Re from the base case: %.1f"
          % (5599.0 * 5e-06 / args.nu))
    print("  NOTE: reference field must be interpolated from the TMR LES grid; "
          "0/UDNS was deliberately not copied.")


if __name__ == "__main__":
    main()
