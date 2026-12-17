/*---------------------------------------------------------------------------*\
Class
    Foam::RASModels::kOmegaSSTTBNN

Description
    k-omega SST carrying a tensor basis neural network anisotropy (Ling,
    Kurzawski and Templeton, J. Fluid Mech. 807 (2016) 155) on the 2-D reduced
    basis, for this study's three-way comparison.

    Derived from kOmegaSSTSpaRTA, so the carrier is identical: kOmegaSSTBase
    over nonlinearEddyViscosity, the correction entering momentum through
    stock nonlinearStress_, production through Pk(), gamma(F1) Pextra/nut
    through omegaSource(), and the basis (I1, I2, T1..T3) from the shared
    kOmegaSSTSpaRTA::tensorBasis() with S = tau symm(G), W = -tau skew(G),
    tau = 1/omega. The SpaRTA term lists must be empty.

    Every outer iteration (iter counted from the start of the solver process):
        bSST        = -(nut/max(k, kMin)) symm(G)          lagged nut, current k
        bModel      = clipR( g1 s1 T1 + g2 s2 T2 + g3 s3 T3 )  mode coupled
                      g = TBNN(clip((I - mu)/sigma, clipLo, clipHi))
                    = bFrozen, read from the start time      mode frozen
                      (not re-evaluated once iter > freezeAfter > 0)
        s           = min(1, iter/rampIters)
        bDelta      = (1 - relax) bDelta + relax s (bModel - bSST)
        nonlinearStress = 2 k bDelta
        Pextra      = -nonlinearStress && G   (productionConvention consistent)
        R           = 0
    clipR is the componentwise realizability box: diagonal to [-1/3, 2/3],
    off-diagonal to [-1/2, 1/2] (switch clipRealizable). It is applied to the
    network output only, never to a frozen field.

    At convergence the implicit Boussinesq stress is cancelled by the explicit
    2k bSST inside nonlinearStress, so the modelled anisotropy is bModel and the
    production is -2k bModel : G.

    constant/tbnnDict (IOdictionary, FoamFile header required), every
    entry required so that no setting is silently defaulted:
    \verbatim
        mode            coupled;     // coupled | frozen
        weightsFile     "<path>";    // coupled only
        bFrozenField    bFrozen;     // frozen only
        relax           0.3;
        rampIters       200;
        freezeAfter     0;
        clipRealizable  yes;
        writeFields     yes;         // bModel bSST bDelta TBNN:g1..3 TBNN:I1 TBNN:I2
                                     // TBNN:T1..3 TBNN:clip
    \endverbatim

    LOADING: load libkOmegaSSTTBNN.so ALONE. It carries its own instance of the
    kOmegaSSTSpaRTA template (and that instance's type name), so it does not
    need libkOmegaSSTSpaRTA.so, and loading both into one process would let the
    dynamic linker mix template code from two builds.

SourceFiles
    kOmegaSSTTBNN.C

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

#ifndef kOmegaSSTTBNN_H
#define kOmegaSSTTBNN_H

#include "kOmegaSSTSpaRTA.H"
#include "IOdictionary.H"
#include "autoPtr.H"
#include "tbnnEval.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

template<class BasicTurbulenceModel>
class kOmegaSSTTBNN
:
    public kOmegaSSTSpaRTA<BasicTurbulenceModel>
{
    // Private Member Functions

        kOmegaSSTTBNN(const kOmegaSSTTBNN&) = delete;
        void operator=(const kOmegaSSTTBNN&) = delete;


protected:

    // Protected Data (declaration order is initialisation order)

        IOdictionary tbnnDict_;

        bool coupled_;
        fileName weightsFile_;
        word bFrozenFieldName_;
        scalar relax_;
        label rampIters_;
        label freezeAfter_;
        bool clipRealizable_;
        bool writeFields_;

        tbnn::TBNN net_;

        //- runTime timeIndex at construction; iter = timeIndex - this
        label startTimeIndex_;

        label nInvClipped_;
        label nRealClipped_;

        volSymmTensorField bModel_;
        volSymmTensorField bSST_;
        volSymmTensorField bDelta_;
        volScalarField I1_;
        volScalarField I2_;
        volScalarField g1_;
        volScalarField g2_;
        volScalarField g3_;
        volScalarField clipFlag_;
        volSymmTensorField T1_;
        volSymmTensorField T2_;
        volSymmTensorField T3_;

        autoPtr<volSymmTensorField> bFrozen_;


    // Protected Member Functions

        IOobject fieldIO(const word& name) const;

        void readTBNNDict();

        //- Evaluate the network on every cell into bModel_
        void evaluateNetwork(const volTensorField& gradU);

        //- The TBNN anisotropy path; replaces the SpaRTA polynomial path
        virtual void correctNonlinearStress(const volTensorField& gradU);


public:

    typedef typename BasicTurbulenceModel::alphaField alphaField;
    typedef typename BasicTurbulenceModel::rhoField rhoField;
    typedef typename BasicTurbulenceModel::transportModel transportModel;


    //- Runtime type information
    TypeName("kOmegaSSTTBNN");


    // Constructors

        kOmegaSSTTBNN
        (
            const alphaField& alpha,
            const rhoField& rho,
            const volVectorField& U,
            const surfaceScalarField& alphaRhoPhi,
            const surfaceScalarField& phi,
            const transportModel& transport,
            const word& propertiesName = turbulenceModel::propertiesName,
            const word& type = typeName
        );


    //- Destructor
    virtual ~kOmegaSSTTBNN() = default;


    // Member Functions

        virtual bool read();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "kOmegaSSTTBNN.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
