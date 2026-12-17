#!/usr/bin/env python3
"""Build OpenFOAM 2412 periodic hill cases from the parameterized hills dataset.

The dataset ships its cases in an OpenFOAM 2.x layout: `constant/RASProperties`,
`pressureGradientExplicitSource` in `system/fvOptions`, and no `nuTilda` field
(the shipped cases were set up for a Reynolds stress model, not Spalart-Allmaras).
OpenFOAM 2412 reads none of that. This script keeps the only things that are
actually data, the mesh and the reference fields, and writes every dictionary
fresh in the 2412 form.

What is kept from the dataset:
  constant/polyMesh   the mesh (14751 cells, 9h by 3.036h by 0.1, h = 1)
  0/UDNS              reference mean velocity, already interpolated onto this mesh
  0/TauDNS            reference Reynolds stress tensor, same mesh

Reference fields are moved to `<case>/reference/` so the solver never sees them
as solution fields.

Flow parameters are taken from the dataset itself rather than from a published
Reynolds number, so the RANS solve and the reference data describe the same flow
by construction: nu = 5e-6 and a bulk velocity constraint Ubar = 0.020188 applied
over the whole domain. The Reynolds number implied by these is computed from the
reference field in `fiml.metrics` and reported there.

Usage:
    python build_hill_cases.py --dataset <path> --out <cases dir> [--slopes 05 08 10 12 15]
"""

import argparse
import os
import re
import shutil
import sys

# Map our case id suffix to the dataset directory name.
SLOPE_DIRS = {
    "05": "case_0p5",
    "08": "case_0p8",
    "10": "case_1p0",
    "12": "case_1p2",
    "15": "case_1p5",
}
SLOPE_ALPHA = {"05": 0.5, "08": 0.8, "10": 1.0, "12": 1.2, "15": 1.5}

NU_DEFAULT = 5.0e-06
UBAR_DEFAULT = 0.020188

HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     |
    \\\\  /    A nd           | www.openfoam.com
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""

FOOTER = "\n// ************************************************************************* //\n"


def write_foam(path, cls, obj, body, location=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    head = HEADER.format(cls=cls, obj=obj)
    if location is not None:
        head = head.replace(
            "    object      %s;" % obj,
            '    location    "%s";\n    object      %s;' % (location, obj),
        )
    with open(path, "w") as fh:
        fh.write(head)
        fh.write(body)
        fh.write(FOOTER)


# ---------------------------------------------------------------------------
# 0/ fields
# ---------------------------------------------------------------------------

def field_U(ubar):
    return """dimensions      [0 1 -1 0 0 0 0];

internalField   uniform (%.9g 0 0);

boundaryField
{
    bottomWall
    {
        type            noSlip;
    }
    topWall
    {
        type            noSlip;
    }
    inlet
    {
        type            cyclic;
    }
    outlet
    {
        type            cyclic;
    }
    defaultFaces
    {
        type            empty;
    }
}
""" % ubar


def field_p():
    return """dimensions      [0 2 -2 0 0 0 0];

internalField   uniform 0;

boundaryField
{
    bottomWall
    {
        type            zeroGradient;
    }
    topWall
    {
        type            zeroGradient;
    }
    inlet
    {
        type            cyclic;
    }
    outlet
    {
        type            cyclic;
    }
    defaultFaces
    {
        type            empty;
    }
}
"""


def field_nuTilda(nu):
    # Start well inside the self-sustaining range of the Spalart-Allmaras model.
    # chi = nuTilda/nu = 8 is above the threshold near chi of order 1 where the
    # fv1 damping suppresses production and the solution relaminarizes, and it is
    # low enough that the initial eddy viscosity does not swamp the mean flow.
    val = 8.0 * nu
    return """dimensions      [0 2 -1 0 0 0 0];

internalField   uniform %.9g;

boundaryField
{
    bottomWall
    {
        type            fixedValue;
        value           uniform 0;
    }
    topWall
    {
        type            fixedValue;
        value           uniform 0;
    }
    inlet
    {
        type            cyclic;
    }
    outlet
    {
        type            cyclic;
    }
    defaultFaces
    {
        type            empty;
    }
}
""" % val


def field_nut():
    return """dimensions      [0 2 -1 0 0 0 0];

internalField   uniform 0;

boundaryField
{
    bottomWall
    {
        type            nutLowReWallFunction;
        value           uniform 0;
    }
    topWall
    {
        type            nutLowReWallFunction;
        value           uniform 0;
    }
    inlet
    {
        type            cyclic;
    }
    outlet
    {
        type            cyclic;
    }
    defaultFaces
    {
        type            empty;
    }
}
"""


def field_beta():
    # beta identically 1 is the baseline model. The inversion driver overwrites
    # the internal field; the boundary conditions never change.
    return """dimensions      [0 0 0 0 0 0 0];

internalField   uniform 1;

boundaryField
{
    bottomWall
    {
        type            zeroGradient;
    }
    topWall
    {
        type            zeroGradient;
    }
    inlet
    {
        type            cyclic;
    }
    outlet
    {
        type            cyclic;
    }
    defaultFaces
    {
        type            empty;
    }
}
"""


# ---------------------------------------------------------------------------
# constant/
# ---------------------------------------------------------------------------

def transport_properties(nu):
    return """transportModel  Newtonian;

nu              [0 2 -1 0 0 0 0] %.9g;
""" % nu


def turbulence_properties(model="SpalartAllmaras", coeffs=""):
    return """simulationType  RAS;

RAS
{
    RASModel        %s;

    turbulence      on;

    printCoeffs     on;
%s}
""" % (model, coeffs)


# ---------------------------------------------------------------------------
# system/
# ---------------------------------------------------------------------------

def control_dict(end_time, write_interval, libs=(), extra_functions=""):
    libline = ""
    if libs:
        libline = "libs            (%s);\n\n" % " ".join('"%s"' % l for l in libs)
    return """application     simpleFoam;

startFrom       startTime;

startTime       0;

stopAt          endTime;

endTime         %d;

deltaT          1;

writeControl    timeStep;

writeInterval   %d;

purgeWrite      0;

writeFormat     ascii;

writePrecision  12;

writeCompression off;

timeFormat      general;

timePrecision   6;

runTimeModifiable false;

%sfunctions
{
    wallShearStress
    {
        type            wallShearStress;
        libs            ("libfieldFunctionObjects.so");
        patches         (bottomWall topWall);
        writeControl    onEnd;
        log             false;
    }

    yPlus
    {
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        writeControl    onEnd;
        log             false;
    }
%s}
""" % (end_time, write_interval, libline, extra_functions)


def fv_schemes():
    # linearUpwind on the momentum convection with a cell limited gradient is the
    # standard second order, bounded choice for steady separated flow. limitedLinear
    # on the turbulence variable keeps nuTilda positive without falling back to
    # first order upwind everywhere.
    return """ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
    limitedGrad     cellLimited Gauss linear 1;
    grad(U)         $limitedGrad;
    grad(nuTilda)   $limitedGrad;
}

divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind limitedGrad;
    div(phi,nuTilda) bounded Gauss limitedLinear 1;
    div(phi,k)      bounded Gauss limitedLinear 1;
    div(phi,omega)  bounded Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method          meshWave;
}
"""


def fv_solution(res_p, res_U, res_nut):
    """Classic SIMPLE with pressure relaxation 0.3 and equation relaxation 0.7.

    Chosen by measurement, not convention.
    The first version of this file used SIMPLEC with relaxation 0.9, on the usual
    reasoning that it needs no pressure under-relaxation and converges in fewer
    iterations. On this case it does not converge at all: the residuals stall from
    about iteration 1000 and the velocity field limit-cycles at roughly 0.09
    percent of peak amplitude indefinitely. Lowering the SIMPLEC relaxation, which
    is the standard response to a stalling solver, makes it worse and eventually
    diverges outright.

    Classic SIMPLE with the textbook 0.3 / 0.7 pair converges cleanly on the same
    mesh with the same schemes, reaching a streamwise velocity residual of 1.5e-12
    and a field stationary to 6.2e-9 over 2000 iterations. Roughly 1000 iterations
    buys one decade of residual.

    This matters more than a convergence tolerance normally would. Ensemble Kalman
    inversion needs the map from the correction field to the observations to be a
    deterministic function. A limit-cycling solver makes it stochastic, which
    corrupts the ensemble covariances the method is built on and would make solver
    jitter indistinguishable from genuine non-uniqueness of the inverse problem.
    """
    return """solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-09;
        relTol          0.01;
    }

    "(U|nuTilda|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-10;
        relTol          0.1;
        nSweeps         1;
    }
}

SIMPLE
{
    consistent      no;
    nNonOrthogonalCorrectors 0;

    // The hill domain is streamwise cyclic and bounded by walls everywhere else,
    // so pressure is only determined up to a constant and needs a reference cell.
    pRefCell        0;
    pRefValue       0;

    residualControl
    {
        p               %g;
        U               %g;
        nuTilda         %g;
        k               %g;
        omega           %g;
    }
}

relaxationFactors
{
    fields
    {
        p               0.3;
    }
    equations
    {
        U               0.7;
        ".*"            0.7;
    }
}
""" % (res_p, res_U, res_nut, res_nut, res_nut)


def fv_options(ubar):
    # The dataset drives the periodic channel with a constant bulk velocity.
    # meanVelocityForce is the 2412 name for what the dataset called
    # pressureGradientExplicitSource.
    return """momentumSource
{
    type            meanVelocityForce;
    selectionMode   all;
    fields          (U);
    Ubar            (%.9g 0 0);
}
""" % ubar


# ---------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------

def read_scalar_from_dict(path, key, default):
    """Read a scalar entry from an OpenFOAM dictionary.

    Line anchored on purpose. A whole file regex matches the substring "nu"
    inside the GNU licence banner that the dataset's 2.x era headers carry, and
    silently returns a number from the wrong place. The dataset writes entries in
    the old repeated name form, `nu  nu [ 0 2 -1 0 0 0 0 ] 5e-06;`, so the value
    is the last number on the line.
    """
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return default
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("//") or not stripped.startswith(key):
            continue
        # entry name must be a whole token
        if not re.match(re.escape(key) + r"(\s|\[)", stripped):
            continue
        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", stripped)
        if nums:
            return float(nums[-1])
    return default


def read_ubar(path, default):
    try:
        txt = open(path).read()
    except OSError:
        return default
    m = re.search(r"Ubar\s*\(\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", txt)
    return float(m.group(1)) if m else default


def mesh_Lx(case_dir):
    """Streamwise period of the mesh: the extent of constant/polyMesh/points in x.

    Only the alpha = 1.0 slope is 9 hill heights long. The parameterized family
    stretches the windward face by alpha, so the domain length is
    9 - (108/28)(1 - alpha) (dataset utility hillShape.py), from about 7.071 at
    alpha = 0.5 to about 10.929 at alpha = 1.5. Reading it from the mesh rather
    than repeating that formula keeps case.json and the cyclic patch pair in
    agreement no matter how the mesh was produced. fiml.metrics adds this value
    to the far end of a reversed-flow interval that straddles the seam, so a
    hard-coded 9.0 put that end in the wrong place on four slopes of five.
    """
    path = os.path.join(case_dir, "constant", "polyMesh", "points")
    with open(path) as fh:
        txt = fh.read()
    body = txt[txt.index("("):]
    xs = [float(s.split()[0]) for s in re.findall(r"\(([^()]*)\)", body) if s.split()]
    return max(xs) - min(xs)


def build_case(src, dst, alpha, nu, ubar, end_time, write_interval,
               res_p, res_U, res_nut, model="SpalartAllmaras"):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)

    # mesh
    shutil.copytree(os.path.join(src, "constant", "polyMesh"),
                    os.path.join(dst, "constant", "polyMesh"))

    # reference fields, kept out of the time directories
    os.makedirs(os.path.join(dst, "reference"), exist_ok=True)
    for name in ("UDNS", "TauDNS"):
        s = os.path.join(src, "0", name)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dst, "reference", name))
        else:
            print("  WARNING: %s not found in %s" % (name, src), file=sys.stderr)

    # 0/
    write_foam(os.path.join(dst, "0", "U"), "volVectorField", "U", field_U(ubar), "0")
    write_foam(os.path.join(dst, "0", "p"), "volScalarField", "p", field_p(), "0")
    write_foam(os.path.join(dst, "0", "nuTilda"), "volScalarField", "nuTilda", field_nuTilda(nu), "0")
    write_foam(os.path.join(dst, "0", "nut"), "volScalarField", "nut", field_nut(), "0")
    write_foam(os.path.join(dst, "0", "beta"), "volScalarField", "beta", field_beta(), "0")

    # constant/
    write_foam(os.path.join(dst, "constant", "transportProperties"),
               "dictionary", "transportProperties", transport_properties(nu), "constant")
    write_foam(os.path.join(dst, "constant", "turbulenceProperties"),
               "dictionary", "turbulenceProperties", turbulence_properties(model), "constant")

    # system/
    write_foam(os.path.join(dst, "system", "controlDict"),
               "dictionary", "controlDict", control_dict(end_time, write_interval), "system")
    write_foam(os.path.join(dst, "system", "fvSchemes"),
               "dictionary", "fvSchemes", fv_schemes(), "system")
    write_foam(os.path.join(dst, "system", "fvSolution"),
               "dictionary", "fvSolution", fv_solution(res_p, res_U, res_nut), "system")
    write_foam(os.path.join(dst, "system", "fvOptions"),
               "dictionary", "fvOptions", fv_options(ubar), "system")

    # a small machine readable record of what this case is
    with open(os.path.join(dst, "case.json"), "w") as fh:
        fh.write(
            '{\n  "alpha": %g,\n  "nu": %.9g,\n  "Ubar": %.9g,\n'
            '  "h": 1.0,\n  "Lx": %s,\n  "Ly": 3.036,\n'
            '  "model": "%s",\n  "source": "%s"\n}\n'
            % (alpha, nu, ubar, repr(mesh_Lx(dst)), model, os.path.basename(src))
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="path to pehill-5-cases-OpenFOAM")
    ap.add_argument("--out", required=True, help="output cases directory")
    ap.add_argument("--slopes", nargs="*", default=list(SLOPE_DIRS.keys()))
    ap.add_argument("--end-time", type=int, default=6000)
    ap.add_argument("--res-p", type=float, default=1e-6)
    ap.add_argument("--res-U", type=float, default=1e-7)
    ap.add_argument("--res-nut", type=float, default=1e-7)
    ap.add_argument("--model", default="SpalartAllmaras")
    ap.add_argument("--prefix", default="PH-a")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for slope in args.slopes:
        src = os.path.join(args.dataset, SLOPE_DIRS[slope])
        dst = os.path.join(args.out, "%s%s" % (args.prefix, slope))
        nu = read_scalar_from_dict(os.path.join(src, "constant", "transportProperties"),
                                   "nu", NU_DEFAULT)
        ubar = read_ubar(os.path.join(src, "system", "fvOptions"), UBAR_DEFAULT)
        build_case(src, dst, SLOPE_ALPHA[slope], nu, ubar,
                   args.end_time, args.end_time,
                   args.res_p, args.res_U, args.res_nut, args.model)
        print("built %s  alpha=%g  nu=%g  Ubar=%g" % (dst, SLOPE_ALPHA[slope], nu, ubar))


if __name__ == "__main__":
    main()
