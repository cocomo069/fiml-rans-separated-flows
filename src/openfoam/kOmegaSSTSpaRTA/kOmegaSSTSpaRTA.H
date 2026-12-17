/*---------------------------------------------------------------------------*\
Class
    Foam::RASModels::kOmegaSSTSpaRTA

Description
    k-omega SST with the SpaRTA model-form corrections of
        Schmelzer, Dwight and Cinnella (2020), Discovery of algebraic
        Reynolds-stress models using sparse symbolic regression,
        Flow, Turbulence and Combustion 104, 579-603 (arXiv:1905.07510),
    implemented for this study's three-way comparison.

    The corrections, eqs. (2)-(5) and (11) of the paper:

        tau_ij = 2k (b_ij + delta_ij/3),   b_ij = -(nu_t/k) S_ij + bDelta_ij
        k:     ... = P_k + R - beta* omega k + diffusion
        omega: ... = gamma/nu_t (P_k + R) - beta omega^2 + diffusion + CD
        R      = 2k bR_ij dU_i/dx_j

    with bDelta and bR tensor polynomials in the basis (eqs. 9, 10)

        T1 = S,  T2 = S.W - W.S,  T3 = S.S - tr(S.S) I/3,  T4 = W.W - tr(W.W) I/3
        I1 = S_mn S_nm,  I2 = W_mn W_nm     (I2 = tr(W.W) is <= 0)
        S_ij = tau 0.5 (dU_i/dx_j + dU_j/dx_i),  W_ij = tau 0.5 (dU_i/dx_j - dU_j/dx_i),  tau = 1/omega
        (the paper's definitions; with OpenFOAM's G = fvc::grad(U), G_ij = dU_j/dx_i, this is
         S = tau symm(G) and W = -tau skew(G))

    HOW IT IS WIRED
    The model is kOmegaSSTBase instantiated over nonlinearEddyViscosity instead of
    eddyViscosity. OpenFOAM's nonlinearEddyViscosity already adds its
    `nonlinearStress_` to R(), to devRhoReff() and, as div(rho nonlinearStress),
    to the momentum equation, so setting nonlinearStress_ = 2k bDelta places the
    correction in the momentum equation by stock code rather than by an override
    written here. The transport-equation terms enter through the base class's
    virtual hooks:
        Pk(G)          augmented production, limited exactly as stock SST limits G
        kSource()      explicit +R
        omegaSource()  explicit gamma(F1) (Pextra + R) / nu_t, with F1 recomputed
                       inside the hook from the same k and omega the base uses
    With all coefficients zero every added term is exactly zero, which is what the
    bitwise equivalence test against stock kOmegaSST checks.

    THE PRODUCTION SIGN (switch `productionConvention`)
    The paper prints P_k = 2k (b0 + bDelta) : grad U. Read literally with
    b0 = -(nu_t/k) S that makes the Boussinesq production negative, so the printed
    sign cannot be taken at face value. Two readings:
        consistent   Pextra = -nonlinearStress && grad U  (= -2k bDelta : grad U)
                     the energy-consistent form, P_k = -tau : grad U, which is what
                     OpenFOAM's own nonlinear models use
        paper        Pextra = +nonlinearStress && grad U
    The stress-sign sensitivity run uses `paper`; the runs reported in this repository use `consistent`.

    COEFFICIENTS
    In kOmegaSSTSpaRTACoeffs, as lists of (tensorIndex I1power I2power coefficient):
        bDeltaTerms  ( (1 2 0 24.94) (1 0 1 2.65) (2 0 0 2.96) ... );
        bRTerms      ( (1 0 0 0.4) );
        bDeltaScale  1;          // the paper's xi, 0.1 where a bDelta model diverges
        productionConvention consistent;   // or paper
    Standard kOmegaSST coefficients are read from the same dictionary.

SourceFiles
    kOmegaSSTSpaRTA.C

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

#ifndef kOmegaSSTSpaRTA_H
#define kOmegaSSTSpaRTA_H

#include "kOmegaSSTBase.H"
#include "RASModel.H"
#include "nonlinearEddyViscosity.H"
#include "FixedList.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

template<class BasicTurbulenceModel>
class kOmegaSSTSpaRTA
:
    public kOmegaSSTBase<nonlinearEddyViscosity<RASModel<BasicTurbulenceModel>>>
{
    typedef kOmegaSSTBase<nonlinearEddyViscosity<RASModel<BasicTurbulenceModel>>>
        baseType;

    // Private Member Functions

        //- No copy construct
        kOmegaSSTSpaRTA(const kOmegaSSTSpaRTA&) = delete;

        //- No copy assignment
        void operator=(const kOmegaSSTSpaRTA&) = delete;


protected:

    // Protected Data

        //- bDelta polynomial terms: (tensorIndex I1power I2power coefficient)
        List<FixedList<scalar, 4>> bDeltaTerms_;

        //- bR polynomial terms, same layout
        List<FixedList<scalar, 4>> bRTerms_;

        //- Overall scale on bDelta (the paper's xi)
        scalar bDeltaScale_;

        //- true: Pextra = -nonlinearStress && gradU; false: the literal paper sign
        bool consistentProduction_;

        //- Extra production from bDelta [m2/s3], written for inspection
        volScalarField Pextra_;

        //- Extra k source R [m2/s3], written for inspection
        volScalarField Rsource_;


    // Protected Member Functions

        //- Read the SpaRTA-specific coefficients
        void readSpaRTACoeffs();

        //- Invariants and basis tensors of eqs. (9), (10), built from grad U with
        //  S = tau symm(G), W = -tau skew(G), tau = 1/omega.
        //  One implementation shared by polynomial() and by the TBNN library
        //  (src/openfoam/kOmegaSSTTBNN), so both comparison columns use the same
        //  S, W, I1, I2 and T1..T4. The expressions and their order are exactly
        //  those polynomial() used before this helper existed (bitwise gate V0).
        struct tensorBasisFields
        {
            tmp<volScalarField> I1;
            tmp<volScalarField> I2;
            tmp<volSymmTensorField> T1;
            tmp<volSymmTensorField> T2;
            tmp<volSymmTensorField> T3;
            tmp<volSymmTensorField> T4;
        };

        tensorBasisFields tensorBasis(const volTensorField& gradU) const;

        //- Tensor polynomial sum over a term list
        tmp<volSymmTensorField> polynomial
        (
            const List<FixedList<scalar, 4>>& terms,
            const volTensorField& gradU
        ) const;

        //- Update nonlinearStress_, Pextra_ and Rsource_ from grad U
        virtual void correctNonlinearStress(const volTensorField& gradU);

        virtual void correctNut(const volScalarField& S2);
        virtual void correctNut();

        //- Augmented, limited production
        virtual tmp<volScalarField::Internal> Pk
        (
            const volScalarField::Internal& G
        ) const;

        //- +R in the k equation
        virtual tmp<fvScalarMatrix> kSource() const;

        //- gamma (Pextra + R) / nu_t in the omega equation
        virtual tmp<fvScalarMatrix> omegaSource() const;


public:

    typedef typename BasicTurbulenceModel::alphaField alphaField;
    typedef typename BasicTurbulenceModel::rhoField rhoField;
    typedef typename BasicTurbulenceModel::transportModel transportModel;


    //- Runtime type information
    TypeName("kOmegaSSTSpaRTA");


    // Constructors

        kOmegaSSTSpaRTA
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
    virtual ~kOmegaSSTSpaRTA() = default;


    // Member Functions

        virtual bool read();

        //- Update the nonlinear stress, then solve k and omega
        virtual void correct();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "kOmegaSSTSpaRTA.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
