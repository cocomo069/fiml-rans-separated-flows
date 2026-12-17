/*---------------------------------------------------------------------------*\
    kOmegaSSTSpaRTA: see kOmegaSSTSpaRTA.H for the model, the wiring and the
    production-sign switch.

License
    Copyright (C) 2026 Taimoor Amin
    This file is part of the FIML RANS separated-flows project. It is derived
    from OpenFOAM v2412 (OpenCFD Ltd, https://www.openfoam.com), whose
    turbulence model sources it is modified from.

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

#include "kOmegaSSTSpaRTA.H"
#include "fvOptions.H"
#include "bound.H"
#include "fvm.H"
#include "fvc.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

template<class BasicTurbulenceModel>
void kOmegaSSTSpaRTA<BasicTurbulenceModel>::readSpaRTACoeffs()
{
    const dictionary& d = this->coeffDict();

    bDeltaTerms_ =
        d.template getOrDefault<List<FixedList<scalar, 4>>>
        (
            "bDeltaTerms", List<FixedList<scalar, 4>>()
        );
    bRTerms_ =
        d.template getOrDefault<List<FixedList<scalar, 4>>>
        (
            "bRTerms", List<FixedList<scalar, 4>>()
        );
    bDeltaScale_ = d.template getOrDefault<scalar>("bDeltaScale", 1.0);

    const word conv =
        d.template getOrDefault<word>("productionConvention", "consistent");
    if (conv == "consistent")
    {
        consistentProduction_ = true;
    }
    else if (conv == "paper")
    {
        consistentProduction_ = false;
    }
    else
    {
        FatalIOErrorInFunction(d)
            << "productionConvention must be 'consistent' or 'paper', got '"
            << conv << "'" << exit(FatalIOError);
    }

    // Validate every term: tensor index 1..4, non-negative integral powers.
    // A malformed term would otherwise silently change the model.
    for (const List<FixedList<scalar, 4>>* lst : {&bDeltaTerms_, &bRTerms_})
    {
        for (const FixedList<scalar, 4>& t : *lst)
        {
            const label n = label(t[0]);
            if
            (
                scalar(n) != t[0] || n < 1 || n > 4
             || t[1] < 0 || t[2] < 0
             || scalar(label(t[1])) != t[1] || scalar(label(t[2])) != t[2]
            )
            {
                FatalIOErrorInFunction(d)
                    << "invalid SpaRTA term " << t
                    << ": expected (tensorIndex[1..4] I1power I2power coefficient)"
                    << " with non-negative integer powers" << exit(FatalIOError);
            }
        }
    }

    Info<< "kOmegaSSTSpaRTA: " << bDeltaTerms_.size() << " bDelta terms, "
        << bRTerms_.size() << " bR terms, bDeltaScale " << bDeltaScale_
        << ", production convention " << conv << nl;
}


template<class BasicTurbulenceModel>
typename kOmegaSSTSpaRTA<BasicTurbulenceModel>::tensorBasisFields
kOmegaSSTSpaRTA<BasicTurbulenceModel>::tensorBasis
(
    const volTensorField& gradU
) const
{
    const volScalarField& omega = this->omega_;

    // tau = 1/omega, guarded against a zero omega
    const volScalarField tau
    (
        scalar(1)/max(omega, dimensionedScalar(omega.dimensions(), SMALL))
    );

    // OpenFOAM's fvc::grad(U) is G_ij = dU_j/dx_i, so skew(G) = 0.5 (dU_j/dx_i - dU_i/dx_j),
    // the NEGATIVE of the rotation tensor the paper defines (p. 6):
    // Omega_ij = tau 0.5 (dU_i/dx_j - dU_j/dx_i). The published coefficients assume the paper's
    // Omega, so W is -skew(G). Only T2 is odd in W; I1, I2, T1, T3, T4 are unaffected. An
    // independent OpenFOAM implementation of the same framework (kOmegaSSTPDABase.C) writes
    // Omegaij = -0.5*(gradU - gradU.T()) for the same reason.
    const volSymmTensorField S(tau*symm(gradU));
    const volTensorField W(-tau*skew(gradU));

    tensorBasisFields basis;

    // Invariants exactly as eqs. (10): I1 = S_mn S_nm, I2 = W_mn W_nm = tr(W.W) <= 0
    basis.I1.reset(tr(S & S).ptr());
    basis.I2.reset(tr(W & W).ptr());

    // Base tensors, eqs. (9)
    basis.T1.reset(new volSymmTensorField(S));
    basis.T2.reset(symm((S & W) - (W & S)).ptr());
    basis.T3.reset(dev(symm(S & S)).ptr());
    basis.T4.reset(dev(symm(W & W)).ptr());

    return basis;
}


template<class BasicTurbulenceModel>
tmp<volSymmTensorField> kOmegaSSTSpaRTA<BasicTurbulenceModel>::polynomial
(
    const List<FixedList<scalar, 4>>& terms,
    const volTensorField& gradU
) const
{
    tmp<volSymmTensorField> tsum
    (
        volSymmTensorField::New
        (
            IOobject::scopedName(this->type(), "polynomial"),
            this->mesh_,
            dimensionedSymmTensor(dimless, Zero)
        )
    );

    if (terms.empty())
    {
        return tsum;
    }

    const tensorBasisFields basis(tensorBasis(gradU));

    const volScalarField& I1 = basis.I1();
    const volScalarField& I2 = basis.I2();
    const volSymmTensorField& T1 = basis.T1();
    const volSymmTensorField& T2 = basis.T2();
    const volSymmTensorField& T3 = basis.T3();
    const volSymmTensorField& T4 = basis.T4();

    volSymmTensorField& sum = tsum.ref();

    for (const FixedList<scalar, 4>& t : terms)
    {
        const label n = label(t[0]);
        const scalar p1 = t[1];
        const scalar p2 = t[2];
        const scalar c = t[3];

        const volScalarField factor(c*pow(I1, p1)*pow(I2, p2));

        switch (n)
        {
            case 1: sum += factor*T1; break;
            case 2: sum += factor*T2; break;
            case 3: sum += factor*T3; break;
            case 4: sum += factor*T4; break;
        }
    }

    return tsum;
}


template<class BasicTurbulenceModel>
void kOmegaSSTSpaRTA<BasicTurbulenceModel>::correctNonlinearStress
(
    const volTensorField& gradU
)
{
    const volScalarField& k = this->k_;

    // Reynolds-stress correction: nonlinearStress = 2 k bDelta  (tau = 2k(b + I/3))
    this->nonlinearStress_ =
        (2*bDeltaScale_)*k*polynomial(bDeltaTerms_, gradU);

    // Extra production from the stress correction
    const volScalarField nlProd(this->nonlinearStress_ && gradU);
    if (consistentProduction_)
    {
        Pextra_ = -nlProd;
    }
    else
    {
        Pextra_ = nlProd;
    }

    // R = 2k bR_ij dU_i/dx_j, eq. (11)
    Rsource_ = 2*k*(polynomial(bRTerms_, gradU) && gradU);
}


template<class BasicTurbulenceModel>
void kOmegaSSTSpaRTA<BasicTurbulenceModel>::correctNut(const volScalarField& S2)
{
    // Identical to kOmegaSST::correctNut: the correction does not change nu_t
    baseType::correctNut(S2);
    BasicTurbulenceModel::correctNut();
}


template<class BasicTurbulenceModel>
void kOmegaSSTSpaRTA<BasicTurbulenceModel>::correctNut()
{
    correctNut(2*magSqr(symm(fvc::grad(this->U_))));
}


template<class BasicTurbulenceModel>
tmp<volScalarField::Internal> kOmegaSSTSpaRTA<BasicTurbulenceModel>::Pk
(
    const volScalarField::Internal& G
) const
{
    // Stock SST limiter applied to the augmented production
    return min
    (
        G + Pextra_(),
        (this->c1_*this->betaStar_)*this->k_()*this->omega_()
    );
}


template<class BasicTurbulenceModel>
tmp<fvScalarMatrix> kOmegaSSTSpaRTA<BasicTurbulenceModel>::kSource() const
{
    const alphaField& alpha = this->alpha_;
    const rhoField& rho = this->rho_;

    return fvm::Su(alpha()*rho()*Rsource_(), this->k_);
}


template<class BasicTurbulenceModel>
tmp<fvScalarMatrix> kOmegaSSTSpaRTA<BasicTurbulenceModel>::omegaSource() const
{
    const alphaField& alpha = this->alpha_;
    const rhoField& rho = this->rho_;
    const volScalarField& k = this->k_;
    const volScalarField& omega = this->omega_;

    // Recompute F1 inside the hook: the base class calls omegaSource() after it
    // has updated omega's wall boundary values, so this F1 matches the one the
    // base computed for its own omega equation.
    const volScalarField CDkOmega
    (
        (2*this->alphaOmega2_)*(fvc::grad(k) & fvc::grad(omega))/omega
    );
    const volScalarField F1(this->F1(CDkOmega));
    const volScalarField::Internal gamma(this->gamma(F1));

    return fvm::Su
    (
        alpha()*rho()*gamma*(Pextra_() + Rsource_())
       /max(this->nut_(), dimensionedScalar(dimViscosity, SMALL)),
        this->omega_
    );
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
kOmegaSSTSpaRTA<BasicTurbulenceModel>::kOmegaSSTSpaRTA
(
    const alphaField& alpha,
    const rhoField& rho,
    const volVectorField& U,
    const surfaceScalarField& alphaRhoPhi,
    const surfaceScalarField& phi,
    const transportModel& transport,
    const word& propertiesName,
    const word& type
)
:
    baseType
    (
        type,
        alpha,
        rho,
        U,
        alphaRhoPhi,
        phi,
        transport,
        propertiesName
    ),
    bDeltaTerms_(),
    bRTerms_(),
    bDeltaScale_(1.0),
    consistentProduction_(true),
    Pextra_
    (
        IOobject
        (
            IOobject::groupName("SpaRTA:Pextra", alphaRhoPhi.group()),
            this->runTime_.timeName(),
            this->mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        this->mesh_,
        dimensionedScalar(sqr(dimVelocity)/dimTime, Zero)
    ),
    Rsource_
    (
        IOobject
        (
            IOobject::groupName("SpaRTA:R", alphaRhoPhi.group()),
            this->runTime_.timeName(),
            this->mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        this->mesh_,
        dimensionedScalar(sqr(dimVelocity)/dimTime, Zero)
    )
{
    readSpaRTACoeffs();

    if (type == typeName)
    {
        this->printCoeffs(type);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
bool kOmegaSSTSpaRTA<BasicTurbulenceModel>::read()
{
    if (baseType::read())
    {
        readSpaRTACoeffs();
        return true;
    }

    return false;
}


template<class BasicTurbulenceModel>
void kOmegaSSTSpaRTA<BasicTurbulenceModel>::correct()
{
    if (!this->turbulence_)
    {
        return;
    }

    // Corrections from the current U, k, omega, explicit in this iteration,
    // then the stock SST k and omega solve, which reads them through the hooks.
    correctNonlinearStress(fvc::grad(this->U_));

    baseType::correct();
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// ************************************************************************* //
