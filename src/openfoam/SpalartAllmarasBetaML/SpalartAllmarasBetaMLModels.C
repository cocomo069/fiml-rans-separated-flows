/*---------------------------------------------------------------------------*\
    SpalartAllmarasBetaMLModels.C  --  FIML project

    Registers Foam::RASModels::SpalartAllmarasBetaML into the existing
    incompressible RAS run-time selection table, the same way
    SpalartAllmarasBetaModels.C registers SpalartAllmarasBeta: include
    the shipped instantiation header for the typedef and macro, include the
    new model, call makeRASModel. No table is redefined, only one more
    entry is added to the one libincompressibleTurbulenceModels.so already
    built.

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

#include "turbulentTransportModels.H"
#include "SpalartAllmarasBetaML.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

makeRASModel(SpalartAllmarasBetaML);

// ************************************************************************* //
