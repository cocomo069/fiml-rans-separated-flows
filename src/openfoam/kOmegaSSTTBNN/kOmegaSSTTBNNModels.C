/*---------------------------------------------------------------------------*\
    Runtime-selection registration for kOmegaSSTTBNN, incompressible RAS.

    kOmegaSSTTBNN derives from the kOmegaSSTSpaRTA template, which is compiled
    into this library from its headers (Make/options adds its directory). The
    SpaRTA template instance's type name and debug switch are defined here as
    well, so that libkOmegaSSTTBNN.so loads on its own. Do not load it together
    with libkOmegaSSTSpaRTA.so (see kOmegaSSTTBNN.H).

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
#include "kOmegaSSTTBNN.H"

defineNamedTemplateTypeNameAndDebug
(
    Foam::RASModels::kOmegaSSTSpaRTA
    <
        Foam::transportModelIncompressibleTurbulenceModel
    >,
    0
);

makeRASModel(kOmegaSSTTBNN);

// ************************************************************************* //
