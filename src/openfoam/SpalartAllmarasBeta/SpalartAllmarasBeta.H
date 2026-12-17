/*---------------------------------------------------------------------------*\
    SpalartAllmarasBeta.H  --  FIML project

Class
    Foam::RASModels::SpalartAllmarasBeta

Description
    Standard Spalart-Allmaras one-equation RAS model (as shipped in
    OpenFOAM's SpalartAllmarasBase / SpalartAllmaras) with a single
    modification: the production term of the nuTilda transport equation
    is multiplied, cell by cell, by a field \c beta read from the case at
    every timestep.

    beta is meant to be overwritten between simpleFoam runs by a field
    inversion / ML driver; the model only reads it (MUST_READ) and writes
    it back out with the rest of the solution (AUTO_WRITE) so the driver
    can see exactly what was used.

    With beta == 1 everywhere the model is bit-for-bit equivalent (up to
    floating point reassociation) to the shipped SpalartAllmaras model:
    see the production line inside correct() below, which is the shipped
    SpalartAllmarasBase::correct() body with beta_() inserted as a single
    extra factor and nothing else touched.

    Usage in constant/turbulenceProperties:
    \verbatim
    RAS
    {
        RASModel        SpalartAllmarasBeta;
        turbulence      on;
        printCoeffs     on;

        SpalartAllmarasBetaCoeffs
        {
            // any SpalartAllmaras coefficient override, plus:
            writeFeatures   true;   // default false
        }
    }
    \endverbatim

    A uniform or non-uniform volScalarField \c beta (dimensionless) must
    exist in the starting time directory (MUST_READ).

    When \c writeFeatures is on, at every solution write time the model
    additionally writes seven normalized scalar fields \c eta1..eta7 (see
    betaFeatures.H for the exact definitions), plus \c Stilda, \c fw and
    the wall distance as \c yWall, all as plain diagnostic output: none of
    them feed back into the solved equation.

SourceFiles
    SpalartAllmarasBeta.C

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

#ifndef Foam_RASModels_SpalartAllmarasBeta_H
#define Foam_RASModels_SpalartAllmarasBeta_H

#include "SpalartAllmaras.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

/*---------------------------------------------------------------------------*\
                   Class SpalartAllmarasBeta Declaration
\*---------------------------------------------------------------------------*/

template<class BasicTurbulenceModel>
class SpalartAllmarasBeta
:
    public SpalartAllmaras<BasicTurbulenceModel>
{
    // Private Member Functions

        //- No copy construct
        SpalartAllmarasBeta(const SpalartAllmarasBeta&) = delete;

        //- No copy assignment
        void operator=(const SpalartAllmarasBeta&) = delete;


protected:

    // Protected Data

        //- Field-inversion multiplier on the nuTilda production term.
        //  Read every run, written back out with the solution.
        volScalarField beta_;

        //- Write eta1..eta7, Stilda, fw and yWall at every write time.
        //  Read from the SpalartAllmarasBetaCoeffs sub-dictionary.
        Switch writeFeatures_;


    // Protected Member Functions

        //- Compute and write the beta-inversion feature set for the
        //  current correct() call. Only called when writeFeatures_ is
        //  true and the current time is a solution write time.
        void writeBetaFeatures
        (
            const volTensorField& gradU,
            const volScalarField& dTilda,
            const volScalarField& Stilda
        ) const;


public:

    typedef typename BasicTurbulenceModel::alphaField alphaField;
    typedef typename BasicTurbulenceModel::rhoField rhoField;
    typedef typename BasicTurbulenceModel::transportModel transportModel;


    //- Runtime type information
    TypeName("SpalartAllmarasBeta");


    // Constructors

        //- Construct from components
        SpalartAllmarasBeta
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
    virtual ~SpalartAllmarasBeta() = default;


    // Member Functions

        //- Re-read model coefficients if they have changed
        virtual bool read();

        //- Correct nuTilda and related properties
        virtual void correct();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "SpalartAllmarasBeta.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
