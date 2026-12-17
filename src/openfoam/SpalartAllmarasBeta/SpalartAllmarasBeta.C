/*---------------------------------------------------------------------------*\
    SpalartAllmarasBeta.C  --  FIML project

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

#include "SpalartAllmarasBeta.H"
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
void SpalartAllmarasBeta<BasicTurbulenceModel>::writeBetaFeatures
(
    const volTensorField& gradU,
    const volScalarField& dTilda,
    const volScalarField& Stilda
) const
{
    const fvMesh& mesh = this->mesh_;
    const word instant(this->runTime_.timeName());

    const volScalarField& nuTilda = this->nuTilda_;
    const volScalarField& nut = this->nut_;
    const volVectorField& U = this->U_;
    const volScalarField& y = this->y_;

    tmp<volScalarField> tnu(this->nu());
    const volScalarField& nu = tnu();

    const volScalarField& p =
        this->mesh_.template lookupObject<volScalarField>("p");
    const volVectorField gradP(fvc::grad(p));

    // fw is Internal-field-only in the shipped model (no boundary values).
    // Wrap it in a full field for diagnostic output, copying the adjacent
    // cell value onto every patch; this copy plays no part in the solved
    // equation, it only makes the written file legible.
    volScalarField fwOut
    (
        IOobject
        (
            "fw",
            instant,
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

    volScalarField StildaOut
    (
        IOobject
        (
            "Stilda",
            instant,
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        Stilda
    );

    volScalarField yWallOut
    (
        IOobject
        (
            "yWall",
            instant,
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        y
    );

    volScalarField eta1Out
    (
        IOobject
        (
            "eta1", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta1(gradU)
    );

    volScalarField eta2Out
    (
        IOobject
        (
            "eta2", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta2(nuTilda, nu)
    );

    volScalarField eta3Out
    (
        IOobject
        (
            "eta3", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta3(nut, gradU, y, nu)
    );

    volScalarField eta4Out
    (
        IOobject
        (
            "eta4", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta4(this->Cb1_, Stilda, nuTilda, this->Cw1_, fwOut, y)
    );

    volScalarField eta5Out
    (
        IOobject
        (
            "eta5", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta5(U, gradP)
    );

    volScalarField eta6Out
    (
        IOobject
        (
            "eta6", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta6(U, gradU)
    );

    volScalarField eta7Out
    (
        IOobject
        (
            "eta7", instant, mesh, IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        betaFeatures::eta7(nuTilda, y)
    );

    fwOut.write();
    StildaOut.write();
    yWallOut.write();
    eta1Out.write();
    eta2Out.write();
    eta3Out.write();
    eta4Out.write();
    eta5Out.write();
    eta6Out.write();
    eta7Out.write();
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
SpalartAllmarasBeta<BasicTurbulenceModel>::SpalartAllmarasBeta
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

    writeFeatures_
    (
        Switch::getOrAddToDict
        (
            "writeFeatures",
            this->coeffDict_,
            false
        )
    )
{
    if (type == typeName)
    {
        this->printCoeffs(type);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

template<class BasicTurbulenceModel>
bool SpalartAllmarasBeta<BasicTurbulenceModel>::read()
{
    if (SpalartAllmaras<BasicTurbulenceModel>::read())
    {
        writeFeatures_.readIfPresent("writeFeatures", this->coeffDict());
        return true;
    }

    return false;
}


template<class BasicTurbulenceModel>
void SpalartAllmarasBeta<BasicTurbulenceModel>::correct()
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
        // reach past its own (and our) production/destruction override:
        // the eddy-viscosity model's bookkeeping correct(), not the
        // nuTilda transport equation.
        eddyViscosity<RASModel<BasicTurbulenceModel>>::correct();

        const volScalarField chi(this->chi());
        const volScalarField fv1(this->fv1(chi));
        const volScalarField ft2(this->ft2(chi));

        tmp<volTensorField> tgradU = fvc::grad(U);
        volScalarField dTilda(this->dTilda(chi, fv1, tgradU()));
        volScalarField Stilda(this->Stilda(chi, fv1, tgradU(), dTilda));

        if (writeFeatures_ && this->runTime_.writeTime())
        {
            writeBetaFeatures(tgradU(), dTilda, Stilda);
        }

        tgradU.clear();

        // ------------------------------------------------------------
        // This is the shipped SpalartAllmarasBase::correct() nuTildaEqn
        // verbatim, with exactly one change: the production line (the
        // first term on the right-hand side) is multiplied by beta_().
        // The destruction fvm::Sp term, the laplacian, the Cb2 term and
        // fvOptions are byte-for-byte what SpalartAllmarasBase.C solves.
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
