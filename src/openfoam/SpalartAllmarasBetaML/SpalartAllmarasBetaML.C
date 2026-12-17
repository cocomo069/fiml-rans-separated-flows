/*---------------------------------------------------------------------------*\
    SpalartAllmarasBetaML.C  --  FIML project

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

#include "SpalartAllmarasBetaML.H"
#include "fvOptions.H"
#include "bound.H"
#include "betaFeatures.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

template<class BasicTurbulenceModel>
void SpalartAllmarasBetaML<BasicTurbulenceModel>::readBetaMLDict()
{
    weightsFile_ = fileName(betaMLDict_.get<fileName>("weightsFile")).expand();

    writeFeatures_ = betaMLDict_.getOrDefault<Switch>("writeFeatures", false);

    relax_ = betaMLDict_.getOrDefault<scalar>("relax", 0.3);
    betaMin_ = betaMLDict_.getOrDefault<scalar>("betaMin", 0.2);
    betaMax_ = betaMLDict_.getOrDefault<scalar>("betaMax", 5.0);
    rampIters_ = betaMLDict_.getOrDefault<label>("rampIters", 200);
    freezeAfter_ = betaMLDict_.getOrDefault<label>("freezeAfter", 0);

    if (betaMLDict_.found("featureSet"))
    {
        featureSet_ = betaMLDict_.get<labelList>("featureSet");
    }
    else
    {
        featureSet_ = labelList{1, 2, 3, 4, 5, 6, 7};
    }

    for (const label idx : featureSet_)
    {
        if (idx < 1 || idx > 7)
        {
            FatalErrorInFunction
                << "betaMLDict: featureSet index " << idx
                << " out of range [1, 7] (eta1..eta7)."
                << exit(FatalError);
        }
    }

    mlp_ = betaML::MLP::readFile(weightsFile_);

    if (mlp_.nInputs() != featureSet_.size())
    {
        FatalErrorInFunction
            << "betaMLDict: featureSet has " << featureSet_.size()
            << " entries but the network read from " << weightsFile_
            << " declares " << mlp_.nInputs() << " inputs. These must "
            << "match: a silent mismatch here evaluates the network on "
            << "the wrong features, exactly the train-versus-deploy "
            << "operator mismatch the "
            << "training pipeline is built to avoid." << exit(FatalError);
    }

    Info<< "SpalartAllmarasBetaML: loaded " << mlp_.layers.size()
        << "-layer network from " << weightsFile_
        << " (" << mlp_.nInputs() << " inputs, featureSet " << featureSet_
        << "), relax " << relax_ << ", betaMin " << betaMin_
        << ", betaMax " << betaMax_ << ", rampIters " << rampIters_
        << ", freezeAfter " << freezeAfter_
        << (mlp_.hasLogClip ? " (log-clipped)" : " (unclipped)") << endl;
}


template<class BasicTurbulenceModel>
void SpalartAllmarasBetaML<BasicTurbulenceModel>::updateBeta
(
    const volTensorField& gradU,
    const volScalarField& dTilda,
    const volScalarField& Stilda
)
{
    const fvMesh& mesh = this->mesh_;
    const label nCells = mesh.nCells();

    const volScalarField& nuTilda = this->nuTilda_;
    const volScalarField& nut = this->nut_;
    const volVectorField& U = this->U_;
    const volScalarField& y = this->y_;

    tmp<volScalarField> tnu(this->nu());
    const volScalarField& nu = tnu();

    const volScalarField& p =
        mesh.template lookupObject<volScalarField>("p");
    const volVectorField gradP(fvc::grad(p));

    // fw() returns an Internal-only field (no boundary values); eta4 needs
    // a full volScalarField, so wrap it exactly the way
    // SpalartAllmarasBeta::writeBetaFeatures does: copy the adjacent cell
    // value onto every patch. That copy plays no part in the solved
    // equation, it only satisfies eta4's signature.
    volScalarField fwOut
    (
        IOobject
        (
            "fw.betaML",
            this->runTime_.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh,
        dimensionedScalar(dimless, Zero)
    );
    fwOut.primitiveFieldRef() = this->fw(Stilda, dTilda);
    {
        volScalarField::Boundary& bf = fwOut.boundaryFieldRef();
        const volScalarField::Boundary& bfc = fwOut.boundaryField();
        forAll(bf, patchi)
        {
            bf[patchi] == bfc[patchi].patchInternalField();
        }
    }

    // The seven features, computed exactly as SpalartAllmarasBeta's
    // writeBetaFeatures does, through the single authoritative header
    // shared with SpalartAllmarasBeta and with the Python training/evaluation side
    // (fiml/features.py).
    tmp<volScalarField> eta[7];
    eta[0] = betaFeatures::eta1(gradU);
    eta[1] = betaFeatures::eta2(nuTilda, nu);
    eta[2] = betaFeatures::eta3(nut, gradU, y, nu);
    eta[3] = betaFeatures::eta4
    (
        this->Cb1_, Stilda, nuTilda, this->Cw1_, fwOut, y
    );
    eta[4] = betaFeatures::eta5(U, gradP);
    eta[5] = betaFeatures::eta6(U, gradU);
    eta[6] = betaFeatures::eta7(nuTilda, y);

    const scalarField* etaField[7];
    for (label i = 0; i < 7; ++i)
    {
        etaField[i] = &eta[i]().primitiveField();
    }

    const label iter = this->runTime_.timeIndex() - startTimeIndex_;
    const scalar s = min
    (
        scalar(1),
        scalar(iter)/scalar(max(rampIters_, label(1)))
    );

    scalarField& betaOld = beta_.primitiveFieldRef();

    std::vector<double> x(static_cast<size_t>(featureSet_.size()));

    for (label c = 0; c < nCells; ++c)
    {
        for (label k = 0; k < featureSet_.size(); ++k)
        {
            const label etaIdx = featureSet_[k] - 1; // 1-based -> 0-based
            x[static_cast<size_t>(k)] = (*etaField[etaIdx])[c];
        }

        const double out = mlp_.forward(x);

        scalar betaNew = static_cast<scalar>(std::exp(out));
        betaNew = min(max(betaNew, betaMin_), betaMax_);

        const scalar betaTarget = 1.0 + s*(betaNew - 1.0);
        betaOld[c] = (1.0 - relax_)*betaOld[c] + relax_*betaTarget;
    }

    beta_.correctBoundaryConditions();
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
SpalartAllmarasBetaML<BasicTurbulenceModel>::SpalartAllmarasBetaML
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
    SpalartAllmaras<BasicTurbulenceModel>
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

    beta_
    (
        IOobject
        (
            "beta",
            this->runTime_.timeName(),
            this->mesh_,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        this->mesh_
    ),

    betaMLDict_
    (
        IOobject
        (
            "betaMLDict",
            this->runTime_.constant(),
            this->mesh_,
            IOobject::MUST_READ_IF_MODIFIED,
            IOobject::NO_WRITE
        )
    ),

    writeFeatures_(false),
    weightsFile_(),
    relax_(0.3),
    betaMin_(0.2),
    betaMax_(5.0),
    rampIters_(200),
    freezeAfter_(0),
    featureSet_(),
    mlp_(),
    startTimeIndex_(this->runTime_.timeIndex())
{
    readBetaMLDict();

    if (type == typeName)
    {
        this->printCoeffs(type);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
bool SpalartAllmarasBetaML<BasicTurbulenceModel>::read()
{
    if (SpalartAllmaras<BasicTurbulenceModel>::read())
    {
        if (betaMLDict_.readIfModified())
        {
            readBetaMLDict();
        }
        return true;
    }

    return false;
}


template<class BasicTurbulenceModel>
void SpalartAllmarasBetaML<BasicTurbulenceModel>::correct()
{
    if (!this->turbulence_)
    {
        return;
    }

    {
        // Local references (identical to SpalartAllmarasBase::correct())
        const alphaField& alpha = this->alpha_;
        const rhoField& rho = this->rho_;
        const surfaceScalarField& alphaRhoPhi = this->alphaRhoPhi_;
        const volVectorField& U = this->U_;
        fv::options& fvOptions(fv::options::New(this->mesh_));

        // Same call the shipped SpalartAllmarasBase::correct() makes to
        // reach past its own (and our) production/destruction override.
        eddyViscosity<RASModel<BasicTurbulenceModel>>::correct();

        const volScalarField chi(this->chi());
        const volScalarField fv1(this->fv1(chi));
        const volScalarField ft2(this->ft2(chi));

        tmp<volTensorField> tgradU = fvc::grad(U);
        volScalarField dTilda(this->dTilda(chi, fv1, tgradU()));
        volScalarField Stilda(this->Stilda(chi, fv1, tgradU(), dTilda));

        const label iter = this->runTime_.timeIndex() - startTimeIndex_;
        if (freezeAfter_ <= 0 || iter <= freezeAfter_)
        {
            updateBeta(tgradU(), dTilda, Stilda);
        }

        if (writeFeatures_ && this->runTime_.writeTime())
        {
            // Diagnostic only, feeds back into nothing: the exact wall
            // distance this model used (this->y_, i.e.
            // wallDist::New(mesh).y()), for external comparison against a
            // Python-side geometric approximation of the same quantity.
            volScalarField yWallOut
            (
                IOobject
                (
                    "yWall",
                    this->runTime_.timeName(),
                    this->mesh_,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE,
                    false
                ),
                this->y_
            );
            yWallOut.write();
        }

        tgradU.clear();

        // ------------------------------------------------------------
        // This is the shipped SpalartAllmarasBase::correct() nuTildaEqn
        // verbatim, with exactly one change: the production line is
        // multiplied by beta_(), the same single-factor change
        // SpalartAllmarasBeta makes. The only difference between this
        // class and SpalartAllmarasBeta is how beta_ itself is obtained
        // (updateBeta() above, versus a plain external read); the
        // production line, the destruction term, the laplacian, the Cb2
        // term and fvOptions are byte-for-byte what SpalartAllmarasBase.C
        // and SpalartAllmarasBeta.C both solve.
        // ------------------------------------------------------------
        tmp<fvScalarMatrix> nuTildaEqn
        (
            fvm::ddt(alpha, rho, this->nuTilda_)
          + fvm::div(alphaRhoPhi, this->nuTilda_)
          - fvm::laplacian(alpha*rho*this->DnuTildaEff(), this->nuTilda_)
          - this->Cb2_/this->sigmaNut_*alpha()*rho()
           *magSqr(fvc::grad(this->nuTilda_)()())
         ==
            beta_()*this->Cb1_*alpha()*rho()*Stilda()*this->nuTilda_()
           *(scalar(1) - ft2())
          - fvm::Sp
            (
                (
                    this->Cw1_*this->fw(Stilda, dTilda)
                  - this->Cb1_/sqr(this->kappa_)*ft2()
                )
               *alpha()*rho()*this->nuTilda_()/sqr(dTilda()),
                this->nuTilda_
            )
          + fvOptions(alpha, rho, this->nuTilda_)
        );

        nuTildaEqn.ref().relax();
        fvOptions.constrain(nuTildaEqn.ref());
        solve(nuTildaEqn);
        fvOptions.correct(this->nuTilda_);
        bound
        (
            this->nuTilda_,
            dimensionedScalar(this->nuTilda_.dimensions(), Zero)
        );
        this->nuTilda_.correctBoundaryConditions();
    }

    this->correctNut();
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// ************************************************************************* //
