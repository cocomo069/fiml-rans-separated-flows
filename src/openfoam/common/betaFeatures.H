/*---------------------------------------------------------------------------*\
    betaFeatures.H  --  shared feature definitions, FIML project

    Header-only inline functions computing the seven scalar features
    eta1..eta7 used by the beta-enabled Spalart-Allmaras closure
    (SpalartAllmarasBeta) and the in-solver ML injection model
    (SpalartAllmarasBetaML). Both libraries include this single file so
    the feature definitions never drift between the training side and the
    inference side. The Python reimplementation in src/fiml/features.py is a
    test against this file, not a second producer.

    Conventions (fixed here, must be matched exactly by features.py):

        gradU      = fvc::grad(U)
        S          = symm(gradU)
        Omega      = skew(gradU)
        magSqrS     = S && S            (Frobenius norm squared, i.e. the
        magSqrOmega = Omega && Omega     OpenFOAM tensor magSqr() primitive)
        magS       = sqrt(2*magSqrS)    (matches the SA Omega() helper's
                                          own convention, sqrt(2)*mag(skew))

    magSqr(T) for a tensor field is OpenFOAM's built-in T && T (sum over all
    nine component products); this is the same primitive SpalartAllmarasBase.C
    uses inside its own Omega() function (Omega = sqrt(2)*mag(skew(gradU)),
    and mag(T) = sqrt(T && T)), so magS above is dimensionally and
    numerically identical to what the shipped SA model calls Omega.

    Every feature is a normalized ratio

        eta = q / (mag(q) + mag(qstar) + SMALL)

    with q the raw quantity and qstar its normalizer, both in matching
    dimensions so the ratio is dimensionless. SMALL is OpenFOAM's built-in
    double-precision constant (1e-15), used literally as named in the design
    note this file implements:

        eta1  q = 0.5*(magSqrOmega - magSqrS)                     qstar = magSqrS
        eta2  q = nuTilda                                          qstar = 100*nu
        eta3  q = sqrt(kProxy)*y/nu, kProxy = nut*magS/0.31         qstar = 50
        eta4  q = Cb1*Stilda*nuTilda            (production)        qstar = Cw1*fw*sqr(nuTilda/y)  (destruction)
        eta5  q = U & fvc::grad(p)                                  qstar = mag(grad p)*mag(U)
        eta6  q = U & (gradU & U)                                   qstar = magSqr(U)*magS
        eta7  q = mag(fvc::grad(nuTilda))*y/nuTilda                  qstar = 1

    Note on eta6: with OpenFOAM's native gradient convention
    (gradU)_ij = dU_j/dx_i (row index i is the differentiation direction,
    column index j is the U component; this is how fvc::grad assembles the
    tensor from Sf*Uf face sums), the definition
    "eta6 = U_i U_j dU_j/dx_i" is exactly the double contraction
    U & (gradU & U), because (gradU & U)_i = sum_j (gradU)_ij U_j
    = sum_j dU_j/dx_i * U_j, and U & that vector sums over i again. That is
    the form implemented below; no transpose of gradU is taken anywhere in
    this file.

    eta4 reduces to production/(production + destruction) in [0, 1] because
    both q and qstar are non-negative by construction; it is not
    dimensionally consistent with the original design-document form, which
    was replaced for exactly this reason.

    Stilda and fw are passed in rather than recomputed here: both derive from
    SpalartAllmarasBase's own protected member functions and are already
    computed once per correct() call by the calling model; recomputing them
    here would duplicate that logic and risk drift from the production and
    destruction terms actually solved.

    This file is deliberately free of anything beyond field algebra so it
    compiles standalone into any turbulence-model translation unit that has
    already pulled in volFields.H and fvcGrad.H (every OpenFOAM turbulence
    model source does).

License
    Copyright (C) 2026 Taimoor Amin
    This file is part of the FIML RANS separated-flows project. It is not
    copied from OpenFOAM, but it is compiled into the libraries that derive
    from OpenFOAM and is released under the same licence.

    This program is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    This program is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
    Public License for more details.

    You should have received a copy of the GNU General Public License along
    with this program. If not, see <https://www.gnu.org/licenses/>.
\*---------------------------------------------------------------------------*/

#ifndef betaFeatures_H
#define betaFeatures_H

#include "volFields.H"
#include "fvcGrad.H"

namespace Foam
{
namespace betaFeatures
{

//- sqrt(2*magSqr(symm(gradU))), the SA-convention strain-rate magnitude
inline tmp<volScalarField> magS(const volTensorField& gradU)
{
    return sqrt(2.0*magSqr(symm(gradU)));
}

//- Generic normalizer: q / (mag(q) + mag(qstar) + SMALL).
//  q and qstar must share dimensions; the result is dimensionless.
inline tmp<volScalarField> normalize
(
    const volScalarField& q,
    const volScalarField& qstar
)
{
    const dimensionedScalar eps(qstar.dimensions(), Foam::SMALL);
    return q/(mag(q) + mag(qstar) + eps);
}

//- eta1: 0.5*(magSqrOmega - magSqrS) normalized by magSqrS
//  (no factor of 2 on either term: magSqrS = S && S exactly, per the
//  conventions above; the factor of 2 belongs only to magS, not magSqrS)
inline tmp<volScalarField> eta1(const volTensorField& gradU)
{
    const volScalarField magSqrS(magSqr(symm(gradU)));
    const volScalarField magSqrOmega(magSqr(skew(gradU)));
    const volScalarField q(0.5*(magSqrOmega - magSqrS));
    return normalize(q, magSqrS);
}

//- eta2: nuTilda normalized by 100*nu
inline tmp<volScalarField> eta2
(
    const volScalarField& nuTilda,
    const volScalarField& nu
)
{
    const volScalarField qstar(100.0*nu);
    return normalize(nuTilda, qstar);
}

//- eta3: sqrt(kProxy)*y/nu normalized by 50, kProxy = nut*magS/0.31
inline tmp<volScalarField> eta3
(
    const volScalarField& nut,
    const volTensorField& gradU,
    const volScalarField& y,
    const volScalarField& nu
)
{
    const volScalarField kProxy
    (
        max(nut*magS(gradU)/0.31, dimensionedScalar(nut.dimensions()/dimTime, 0))
    );
    const volScalarField q(sqrt(kProxy)*y/nu);
    const dimensionedScalar qstar(q.dimensions(), 50.0);
    const dimensionedScalar eps(q.dimensions(), Foam::SMALL);
    return q/(mag(q) + qstar + eps);
}

//- eta4: production Cb1*Stilda*nuTilda normalized by destruction
//  Cw1*fw*sqr(nuTilda/y); reduces to production/(production+destruction)
inline tmp<volScalarField> eta4
(
    const dimensionedScalar& Cb1,
    const volScalarField& Stilda,
    const volScalarField& nuTilda,
    const dimensionedScalar& Cw1,
    const volScalarField& fw,
    const volScalarField& y
)
{
    const volScalarField q(Cb1*Stilda*nuTilda);
    const volScalarField qstar(Cw1*fw*sqr(nuTilda/y));
    return normalize(q, qstar);
}

//- eta5: U & grad(p) normalized by mag(grad p)*mag(U)
inline tmp<volScalarField> eta5
(
    const volVectorField& U,
    const volVectorField& gradP
)
{
    const volScalarField q(U & gradP);
    const volScalarField qstar(mag(gradP)*mag(U));
    return normalize(q, qstar);
}

//- eta6: U_i U_j dU_j/dx_i, i.e. U & (gradU & U), normalized by
//  magSqr(U)*magS
inline tmp<volScalarField> eta6
(
    const volVectorField& U,
    const volTensorField& gradU
)
{
    const volScalarField q(U & (gradU & U));
    const volScalarField qstar(magSqr(U)*magS(gradU));
    return normalize(q, qstar);
}

//- eta7: mag(grad nuTilda)*y/nuTilda normalized by 1
inline tmp<volScalarField> eta7
(
    const volScalarField& nuTilda,
    const volScalarField& y
)
{
    const volScalarField gradNuTildaMag(mag(fvc::grad(nuTilda)));
    const volScalarField nuTildaSafe
    (
        max(nuTilda, dimensionedScalar(nuTilda.dimensions(), Foam::SMALL))
    );
    const volScalarField q(gradNuTildaMag*y/nuTildaSafe);
    const dimensionedScalar qstar(q.dimensions(), 1.0);
    const dimensionedScalar eps(q.dimensions(), Foam::SMALL);
    return q/(mag(q) + qstar + eps);
}

} // End namespace betaFeatures
} // End namespace Foam

#endif

// ************************************************************************* //
