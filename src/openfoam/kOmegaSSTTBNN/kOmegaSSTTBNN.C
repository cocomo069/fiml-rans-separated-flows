/*---------------------------------------------------------------------------*\
    kOmegaSSTTBNN: see kOmegaSSTTBNN.H for the model, the dictionary and the
    loading rule.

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

#include "kOmegaSSTTBNN.H"
#include "fvc.H"
#include "zeroGradientFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

template<class BasicTurbulenceModel>
IOobject kOmegaSSTTBNN<BasicTurbulenceModel>::fieldIO(const word& name) const
{
    return IOobject
    (
        name,
        this->runTime_.timeName(),
        this->mesh_,
        IOobject::NO_READ,
        writeFields_ ? IOobject::AUTO_WRITE : IOobject::NO_WRITE
    );
}


template<class BasicTurbulenceModel>
void kOmegaSSTTBNN<BasicTurbulenceModel>::readTBNNDict()
{
    const dictionary& d = tbnnDict_;

    const word mode(d.get<word>("mode"));
    if (mode == "coupled")
    {
        coupled_ = true;
    }
    else if (mode == "frozen")
    {
        coupled_ = false;
    }
    else
    {
        FatalIOErrorInFunction(d)
            << "tbnnDict: mode must be 'coupled' or 'frozen', got '" << mode
            << "'" << exit(FatalIOError);
    }

    relax_ = d.get<scalar>("relax");
    rampIters_ = d.get<label>("rampIters");
    freezeAfter_ = d.get<label>("freezeAfter");
    clipRealizable_ = d.get<Switch>("clipRealizable");
    const bool wf = d.get<Switch>("writeFields");

    if (relax_ < 0 || relax_ > 1)
    {
        FatalIOErrorInFunction(d)
            << "tbnnDict: relax must lie in [0, 1], got " << relax_
            << exit(FatalIOError);
    }
    if (rampIters_ < 1)
    {
        FatalIOErrorInFunction(d)
            << "tbnnDict: rampIters must be at least 1, got " << rampIters_
            << exit(FatalIOError);
    }
    if (wf != writeFields_)
    {
        FatalIOErrorInFunction(d)
            << "tbnnDict: writeFields cannot change while the solver runs"
            << exit(FatalIOError);
    }

    if (coupled_)
    {
        weightsFile_ = d.get<fileName>("weightsFile").expand();
        try
        {
            net_ = tbnn::TBNN::readFile(weightsFile_);
        }
        catch (const std::exception& e)
        {
            FatalErrorInFunction
                << e.what() << exit(FatalError);
        }
        if (net_.nInv != 2 || net_.nBasis != 3)
        {
            FatalErrorInFunction
                << "weights file " << weightsFile_ << " declares "
                << net_.nInv << " invariants and " << net_.nBasis
                << " basis tensors; the 2-D TBNN needs 2 and 3"
                << exit(FatalError);
        }
    }
    else
    {
        bFrozenFieldName_ = d.get<word>("bFrozenField");
    }

    Info<< "kOmegaSSTTBNN: mode " << mode;
    if (coupled_)
    {
        Info<< ", weights " << weightsFile_ << " (" << net_.nInv
            << " invariants, " << net_.nBasis << " basis tensors, "
            << label(net_.layers.size()) << " layers, " << net_.activation
            << " " << net_.leak << ", mu (" << net_.mu[0] << " " << net_.mu[1]
            << "), sigma (" << net_.sigma[0] << " " << net_.sigma[1]
            << "), input clip [" << net_.clipLo << ", " << net_.clipHi
            << "], basis scales (" << net_.basisScale[0] << " "
            << net_.basisScale[1] << " " << net_.basisScale[2] << "))";
    }
    else
    {
        Info<< ", frozen field " << bFrozenFieldName_;
    }
    Info<< ", relax " << relax_ << ", rampIters " << rampIters_
        << ", freezeAfter " << freezeAfter_ << ", clipRealizable "
        << clipRealizable_ << ", writeFields " << writeFields_ << nl;
}


template<class BasicTurbulenceModel>
void kOmegaSSTTBNN<BasicTurbulenceModel>::evaluateNetwork
(
    const volTensorField& gradU
)
{
    const typename kOmegaSSTSpaRTA<BasicTurbulenceModel>::tensorBasisFields
        basis(this->tensorBasis(gradU));

    const scalarField& I1 = basis.I1().primitiveField();
    const scalarField& I2 = basis.I2().primitiveField();
    const symmTensorField& T1 = basis.T1().primitiveField();
    const symmTensorField& T2 = basis.T2().primitiveField();
    const symmTensorField& T3 = basis.T3().primitiveField();

    symmTensorField& bm = bModel_.primitiveFieldRef();
    scalarField& g1 = g1_.primitiveFieldRef();
    scalarField& g2 = g2_.primitiveFieldRef();
    scalarField& g3 = g3_.primitiveFieldRef();
    scalarField& flag = clipFlag_.primitiveFieldRef();

    const scalar s1 = net_.basisScale[0];
    const scalar s2 = net_.basisScale[1];
    const scalar s3 = net_.basisScale[2];

    const scalar dLo = -1.0/3.0;
    const scalar dHi = 2.0/3.0;
    const scalar oLo = -0.5;
    const scalar oHi = 0.5;

    nInvClipped_ = 0;
    nRealClipped_ = 0;

    double inv[2];
    double x[2];
    double g[3];

    forAll(bm, celli)
    {
        inv[0] = I1[celli];
        inv[1] = I2[celli];
        const bool invClipped = net_.inputs(inv, x);
        net_.forward(x, g);

        symmTensor b
        (
            (g[0]*s1)*T1[celli] + (g[1]*s2)*T2[celli] + (g[2]*s3)*T3[celli]
        );

        bool realClipped = false;
        if (clipRealizable_)
        {
            auto clamp = [&realClipped](scalar& v, const scalar lo, const scalar hi)
            {
                if (v < lo)
                {
                    v = lo;
                    realClipped = true;
                }
                else if (v > hi)
                {
                    v = hi;
                    realClipped = true;
                }
            };
            clamp(b.xx(), dLo, dHi);
            clamp(b.xy(), oLo, oHi);
            clamp(b.xz(), oLo, oHi);
            clamp(b.yy(), dLo, dHi);
            clamp(b.yz(), oLo, oHi);
            clamp(b.zz(), dLo, dHi);
        }

        bm[celli] = b;
        g1[celli] = g[0];
        g2[celli] = g[1];
        g3[celli] = g[2];
        flag[celli] = (invClipped ? 1 : 0) + (realClipped ? 2 : 0);
        if (invClipped) ++nInvClipped_;
        if (realClipped) ++nRealClipped_;
    }

    bModel_.correctBoundaryConditions();

    if (writeFields_)
    {
        g1_.correctBoundaryConditions();
        g2_.correctBoundaryConditions();
        g3_.correctBoundaryConditions();
        clipFlag_.correctBoundaryConditions();
        I1_.primitiveFieldRef() = I1;
        I2_.primitiveFieldRef() = I2;
        T1_.primitiveFieldRef() = T1;
        T2_.primitiveFieldRef() = T2;
        T3_.primitiveFieldRef() = T3;
        I1_.correctBoundaryConditions();
        I2_.correctBoundaryConditions();
        T1_.correctBoundaryConditions();
        T2_.correctBoundaryConditions();
        T3_.correctBoundaryConditions();
    }
}


template<class BasicTurbulenceModel>
void kOmegaSSTTBNN<BasicTurbulenceModel>::correctNonlinearStress
(
    const volTensorField& gradU
)
{
    const volScalarField& k = this->k_;
    const volScalarField& nut = this->nut_;
    const label iter = this->runTime_.timeIndex() - startTimeIndex_;

    // Boussinesq anisotropy of the carrier: the lagged nut and the current k,
    // exactly what correct() sees at this point
    bSST_ = -(nut/max(k, this->kMin_))*symm(gradU);

    const bool update = (freezeAfter_ <= 0 || iter <= freezeAfter_);
    if (update)
    {
        if (coupled_)
        {
            evaluateNetwork(gradU);
        }
        else
        {
            bModel_ = bFrozen_();
        }
    }

    const scalar s =
        min(scalar(1), scalar(iter)/scalar(max(rampIters_, label(1))));

    bDelta_ = (1 - relax_)*bDelta_ + (relax_*s)*(bModel_ - bSST_);

    // Reynolds-stress correction, tau = 2k(b + I/3): the Boussinesq part stays
    // implicit in the momentum equation and bDelta carries the difference
    this->nonlinearStress_ = 2*k*bDelta_;

    const volScalarField nlProd(this->nonlinearStress_ && gradU);
    if (this->consistentProduction_)
    {
        this->Pextra_ = -nlProd;
    }
    else
    {
        this->Pextra_ = nlProd;
    }

    if (iter <= 1 || this->runTime_.writeTime())
    {
        Info<< "TBNN: iteration " << iter << ", "
            << (coupled_ ? (update ? "network evaluated" : "network frozen")
                         : "frozen field")
            << ", ramp " << s << ", invariant clip " << nInvClipped_
            << " cells, realizability clip " << nRealClipped_
            << " cells, max|bDelta| " << gMax(mag(bDelta_.primitiveField()))
            << nl;
    }
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
kOmegaSSTTBNN<BasicTurbulenceModel>::kOmegaSSTTBNN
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
    kOmegaSSTSpaRTA<BasicTurbulenceModel>
    (
        alpha,
        rho,
        U,
        alphaRhoPhi,
        phi,
        transport,
        propertiesName,
        type
    ),
    tbnnDict_
    (
        IOobject
        (
            "tbnnDict",
            this->runTime_.constant(),
            this->mesh_,
            IOobject::MUST_READ_IF_MODIFIED,
            IOobject::NO_WRITE
        )
    ),
    coupled_(true),
    weightsFile_(),
    bFrozenFieldName_("bFrozen"),
    relax_(0),
    rampIters_(1),
    freezeAfter_(0),
    clipRealizable_(true),
    writeFields_(tbnnDict_.get<Switch>("writeFields")),
    net_(),
    startTimeIndex_(this->runTime_.timeIndex()),
    nInvClipped_(0),
    nRealClipped_(0),
    bModel_
    (
        fieldIO("bModel"), this->mesh_, dimensionedSymmTensor(dimless, Zero),
        zeroGradientFvPatchField<symmTensor>::typeName
    ),
    bSST_
    (
        fieldIO("bSST"), this->mesh_, dimensionedSymmTensor(dimless, Zero),
        zeroGradientFvPatchField<symmTensor>::typeName
    ),
    bDelta_
    (
        fieldIO("bDelta"), this->mesh_, dimensionedSymmTensor(dimless, Zero),
        zeroGradientFvPatchField<symmTensor>::typeName
    ),
    I1_
    (
        fieldIO("TBNN:I1"), this->mesh_, dimensionedScalar(dimless, Zero),
        zeroGradientFvPatchField<scalar>::typeName
    ),
    I2_
    (
        fieldIO("TBNN:I2"), this->mesh_, dimensionedScalar(dimless, Zero),
        zeroGradientFvPatchField<scalar>::typeName
    ),
    g1_
    (
        fieldIO("TBNN:g1"), this->mesh_, dimensionedScalar(dimless, Zero),
        zeroGradientFvPatchField<scalar>::typeName
    ),
    g2_
    (
        fieldIO("TBNN:g2"), this->mesh_, dimensionedScalar(dimless, Zero),
        zeroGradientFvPatchField<scalar>::typeName
    ),
    g3_
    (
        fieldIO("TBNN:g3"), this->mesh_, dimensionedScalar(dimless, Zero),
        zeroGradientFvPatchField<scalar>::typeName
    ),
    clipFlag_
    (
        fieldIO("TBNN:clip"), this->mesh_, dimensionedScalar(dimless, Zero),
        zeroGradientFvPatchField<scalar>::typeName
    ),
    T1_
    (
        fieldIO("TBNN:T1"), this->mesh_, dimensionedSymmTensor(dimless, Zero),
        zeroGradientFvPatchField<symmTensor>::typeName
    ),
    T2_
    (
        fieldIO("TBNN:T2"), this->mesh_, dimensionedSymmTensor(dimless, Zero),
        zeroGradientFvPatchField<symmTensor>::typeName
    ),
    T3_
    (
        fieldIO("TBNN:T3"), this->mesh_, dimensionedSymmTensor(dimless, Zero),
        zeroGradientFvPatchField<symmTensor>::typeName
    ),
    bFrozen_()
{
    // The inherited polynomial path must contribute nothing
    if (!this->bDeltaTerms_.empty() || !this->bRTerms_.empty())
    {
        FatalErrorInFunction
            << "kOmegaSSTTBNN: bDeltaTerms and bRTerms must be empty in "
            << type << "Coeffs; the TBNN anisotropy replaces the SpaRTA "
            << "polynomial" << exit(FatalError);
    }
    if (this->bDeltaScale_ != 1)
    {
        FatalErrorInFunction
            << "kOmegaSSTTBNN: bDeltaScale must be 1 (it is not used by the "
            << "TBNN path and a different value would suggest otherwise)"
            << exit(FatalError);
    }

    readTBNNDict();

    if (!coupled_)
    {
        bFrozen_.reset
        (
            new volSymmTensorField
            (
                IOobject
                (
                    bFrozenFieldName_,
                    this->runTime_.timeName(),
                    this->mesh_,
                    IOobject::MUST_READ,
                    IOobject::NO_WRITE
                ),
                this->mesh_
            )
        );
        if (bFrozen_().dimensions() != dimless)
        {
            FatalErrorInFunction
                << "frozen anisotropy " << bFrozenFieldName_
                << " must be dimensionless" << exit(FatalError);
        }
        Info<< "kOmegaSSTTBNN: read " << bFrozenFieldName_ << " from time "
            << this->runTime_.timeName() << ", max|b| "
            << gMax(mag(bFrozen_().primitiveField())) << nl;
    }

    if (type == typeName)
    {
        this->printCoeffs(type);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
bool kOmegaSSTTBNN<BasicTurbulenceModel>::read()
{
    if (kOmegaSSTSpaRTA<BasicTurbulenceModel>::read())
    {
        if (tbnnDict_.readIfModified())
        {
            readTBNNDict();
        }
        return true;
    }

    return false;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// ************************************************************************* //
