#!/usr/bin/env python3
"""Write OpenFOAM dictionaries for the NASA TMR verification cases.

Two parts, because they must be written at different points of the build:

  --part system   constant/ and system/  (needed before plot3dToFoam runs)
  --part fields   0/                     (written AFTER createPatch -overwrite,
                                          which otherwise edits existing 0/
                                          fields and would clobber these BCs)

NUMERICS ARE THE CAMPAIGN'S, ON PURPOSE
---------------------------------------
Schemes, linear solvers and relaxation are copied from the periodic hill cases
(PH-a10) that every inversion and a posteriori run in this study used: SIMPLE
p 0.3 / U 0.7 / nuTilda 0.7, linearUpwind with limited gradient for U,
limitedLinear for nuTilda, meshWave wall distance, stock SpalartAllmaras with the
ft2 term inactive (as printed in the campaign logs). Verifying a differently
configured solver would verify something the study never used. The one change is
that `pRefCell` is dropped: both cases have an outlet with fixed pressure.

CASE DEFINITIONS (TMR, tmbwg.github.io/turbmodels)
--------------------------------------------------
flatplate  Re = 5e6 per unit length (U = 1, L = 1, nu = 2e-7). Plate from x = 0
           to x = 2, symmetry ahead of it. Farfield SA nu-tilde >= 3 nu, used
           as exactly 3 nu at inflow and at the freestream top boundary. TMR's
           top boundary is a Riemann farfield; the incompressible analogue here is
           freestreamVelocity / freestreamPressure. M = 0.2 in the reference;
           this is an incompressible solve, compared against the incompressible
           reference codes first.
bfs        Re_H approximately 36000 (U = 1, H = 1, nu = 1/36000). Inflow at
           x = -130 with a naturally developing boundary layer, which is why the
           upstream block is 130 H long. Both top and bottom walls are viscous
           (TMR). Back-pressure outlet. nu-tilde = 3 nu at inflow. The reference
           velocity is the centre-channel velocity near x = -4, measured from the
           solution by the scorer rather than assumed to be the inflow value.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HDR = """FoamFile
{
    version     2.0;
    format      ascii;
    class       %s;
    location    "%s";
    object      %s;
}
"""

CASES = {
    "flatplate": dict(nu=2.0e-7, end=20000, write=2000,
                      walls=["plate"], shear_patches=["plate"]),
    "bfs": dict(nu=1.0 / 36000.0, end=30000, write=3000,
                walls=["topWall", "upstreamWall", "stepWall", "downstreamWall"],
                shear_patches=["upstreamWall", "stepWall", "downstreamWall", "topWall"]),
}


def w(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_system(case, kind):
    c = CASES[kind]
    nu = c["nu"]
    w(case / "constant" / "transportProperties",
      HDR % ("dictionary", "constant", "transportProperties")
      + "\ntransportModel  Newtonian;\nnu              [0 2 -1 0 0 0 0] %.10e;\n" % nu)
    w(case / "constant" / "turbulenceProperties",
      HDR % ("dictionary", "constant", "turbulenceProperties")
      + "\nsimulationType  RAS;\n\nRAS\n{\n    RASModel        SpalartAllmaras;\n"
        "    turbulence      on;\n    printCoeffs     on;\n}\n")
    w(case / "system" / "controlDict",
      HDR % ("dictionary", "system", "controlDict")
      + """
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         %d;
deltaT          1;
writeControl    timeStep;
writeInterval   %d;
purgeWrite      3;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{
    wallShearStress
    {
        type            wallShearStress;
        libs            ("libfieldFunctionObjects.so");
        patches         (%s);
        writeControl    writeTime;
        log             false;
    }

    yPlus
    {
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        writeControl    writeTime;
        log             false;
    }
}
""" % (c["end"], c["write"], " ".join(c["shear_patches"])))
    w(case / "system" / "fvSchemes",
      HDR % ("dictionary", "system", "fvSchemes")
      + """
ddtSchemes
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
""")
    w(case / "system" / "fvSolution",
      HDR % ("dictionary", "system", "fvSolution")
      + """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-09;
        relTol          0.01;
    }

    "(U|nuTilda)"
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

    residualControl
    {
        p               1e-07;
        U               1e-08;
        nuTilda         1e-08;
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
""")


def field(cls, obj, dims, internal, patches):
    body = "\n".join("    %s\n    {\n%s\n    }" % (name, "\n".join("        " + l for l in lines))
                     for name, lines in patches)
    return (HDR % (cls, "0", obj)
            + "\ndimensions      %s;\n\ninternalField   %s;\n\nboundaryField\n{\n%s\n}\n"
            % (dims, internal, body))


def write_fields(case, kind):
    c = CASES[kind]
    nt = 3.0 * c["nu"]
    ntv = "uniform %.10e" % nt
    U, P, NT, NUT = [], [], [], []

    def add(name, u, p, ntl, nutl):
        U.append((name, u))
        P.append((name, p))
        NT.append((name, ntl))
        NUT.append((name, nutl))

    wallU = ["type noSlip;"]
    wallP = ["type zeroGradient;"]
    wallNT = ["type fixedValue;", "value uniform 0;"]
    wallNUT = ["type nutLowReWallFunction;", "value uniform 0;"]
    calc = ["type calculated;", "value uniform 0;"]
    empty = ["type empty;"]

    add("frontAndBack", empty, empty, empty, empty)
    add("inlet", ["type fixedValue;", "value uniform (1 0 0);"], ["type zeroGradient;"],
        ["type fixedValue;", "value %s;" % ntv], calc)

    if kind == "flatplate":
        add("outlet", ["type zeroGradient;"], ["type fixedValue;", "value uniform 0;"],
            ["type zeroGradient;"], calc)
        add("top",
            ["type freestreamVelocity;", "freestreamValue uniform (1 0 0);", "value uniform (1 0 0);"],
            ["type freestreamPressure;", "freestreamValue uniform 0;", "value uniform 0;"],
            ["type freestream;", "freestreamValue %s;" % ntv, "value %s;" % ntv], calc)
        sym = ["type symmetryPlane;"]
        add("symmetryPlane", sym, sym, sym, sym)
        add("plate", wallU, wallP, wallNT, wallNUT)
    else:
        add("outlet",
            ["type inletOutlet;", "inletValue uniform (0 0 0);", "value uniform (1 0 0);"],
            ["type fixedValue;", "value uniform 0;"],
            ["type inletOutlet;", "inletValue %s;" % ntv, "value %s;" % ntv], calc)
        for wname in c["walls"]:
            add(wname, wallU, wallP, wallNT, wallNUT)

    w(case / "0" / "U", field("volVectorField", "U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", U))
    w(case / "0" / "p", field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "uniform 0", P))
    w(case / "0" / "nuTilda", field("volScalarField", "nuTilda", "[0 2 -1 0 0 0 0]", ntv, NT))
    w(case / "0" / "nut", field("volScalarField", "nut", "[0 2 -1 0 0 0 0]", "uniform 0", NUT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("kind", choices=list(CASES))
    ap.add_argument("--part", choices=["system", "fields"], required=True)
    a = ap.parse_args()
    case = Path(a.case)
    if a.part == "system":
        write_system(case, a.kind)
    else:
        write_fields(case, a.kind)
    print("wrote %s part for %s at %s" % (a.part, a.kind, case))


if __name__ == "__main__":
    main()
