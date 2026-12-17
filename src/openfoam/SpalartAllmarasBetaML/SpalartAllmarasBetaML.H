/*---------------------------------------------------------------------------*\
    SpalartAllmarasBetaML.H  --  FIML project

Class
    Foam::RASModels::SpalartAllmarasBetaML

Description
    Standard Spalart-Allmaras one-equation RAS model, derived the same way
    as SpalartAllmarasBeta from the shipped RASModels::SpalartAllmaras,
    with the production term multiplied by a field \c beta. The difference
    from SpalartAllmarasBeta is where beta comes from: instead of being
    purely externally written between runs, beta is evaluated every outer
    iteration from the current solution by a small feed-forward network
    (an MLP, architecture and weights read from a text file), through the
    same seven features betaFeatures.H defines for SpalartAllmarasBeta. This is what makes
    the correction a posteriori: the network sees the solution it is
    correcting, not a fixed field computed once beforehand.

    Kept deriving from SpalartAllmaras<BasicTurbulenceModel> (the same base
    SpalartAllmarasBeta derives from), not from SpalartAllmarasBeta itself,
    so the "one term changed relative to the shipped model" property stays
    auditable by direct comparison of the two derived classes' correct()
    bodies. The only textual difference between this
    class's correct() and SpalartAllmarasBeta's is how beta_ is computed
    before the production line is assembled: SpalartAllmarasBeta reads it
    and stops there; this class calls updateBeta() first, which evaluates
    the network and folds the result into beta_ through a ramp and a
    relaxation. The production line itself, and everything else in the
    nuTildaEqn, is textually identical to both.

    Reads \c constant/betaMLDict:
    \verbatim
    weightsFile     "<path>";     // required, expanded ($FOAM_CASE etc.)
    relax           0.3;          // optional, default 0.3
    betaMin         0.2;          // optional, default 0.2
    betaMax         5;            // optional, default 5
    rampIters       200;          // optional, default 200
    freezeAfter     0;            // optional, default 0 (never freeze)
    featureSet      (1 2 3 4 5 6 7); // optional, default all seven, in order
    \endverbatim

    featureSet lists, in the order the network expects them, which of
    eta1..eta7 (1-based, matching the field names betaFeatures.H documents)
    feed the network's input layer. Its length must equal the network's
    number of inputs (the first layer's nIn in the weights file); this is
    checked at construction and is a fatal error otherwise, since a silent
    mismatch here is exactly the train-versus-deploy operator mismatch this
    project has already been bitten by three times.

    Per outer iteration, updateBeta() does, cell by cell:
    \verbatim
        out          = MLP(features)                     // log space
        beta_new     = clip(exp(out), betaMin, betaMax)
        s            = min(1, iter / rampIters)           // iter: outer
                                                           // iterations since
                                                           // this solver
                                                           // invocation
                                                           // started
        beta_target  = 1 + s*(beta_new - 1)
        beta         = (1 - relax)*beta_old + relax*beta_target
    \endverbatim
    and, if freezeAfter > 0 and iter exceeds it, beta is left unchanged
    (the network is still evaluated for iter's sake but its result is
    discarded; skipping the update block also skips the evaluation, which
    is what is actually implemented: once frozen, beta simply keeps
    whatever value it last held).

    The ramp exists because, without it, the very first iteration applies a
    correction of order 2 (beta ranges over [0.2, 5]) to what is usually a
    converged, uncorrected baseline solution, which can and does destabilize
    the solve before the field has had a chance to adjust. Ramping s from 0
    to 1 over rampIters iterations means the first iteration is applied at
    (nearly) beta = 1 and the full correction only appears once the solution
    has had rampIters iterations to move together with it.

    iter is counted relative to \c runTime_.timeIndex() at construction, not
    from an absolute time value, so it restarts at 0 every time a new
    simpleFoam process is started against this model, including a warm
    restart: this is a deliberate simplification that keeps the ramp well-defined without
    persisting extra state, at the cost of re-ramping if a coupled run is
    stopped and restarted mid-ramp.

SourceFiles
    SpalartAllmarasBetaML.C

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

#ifndef Foam_RASModels_SpalartAllmarasBetaML_H
#define Foam_RASModels_SpalartAllmarasBetaML_H

#include "SpalartAllmaras.H"
#include "mlpEval.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace RASModels
{

/*---------------------------------------------------------------------------*\
                  Class SpalartAllmarasBetaML Declaration
\*---------------------------------------------------------------------------*/

template<class BasicTurbulenceModel>
class SpalartAllmarasBetaML
:
    public SpalartAllmaras<BasicTurbulenceModel>
{
    // Private Member Functions

        //- No copy construct
        SpalartAllmarasBetaML(const SpalartAllmarasBetaML&) = delete;

        //- No copy assignment
        void operator=(const SpalartAllmarasBetaML&) = delete;


protected:

    // Protected Data

        //- Network-evaluated multiplier on the nuTilda production term.
        //  Read at construction (whatever is in the starting time
        //  directory; usually uniform 1), overwritten by updateBeta() every
        //  correct() call, written back out with the solution.
        volScalarField beta_;

        //- constant/betaMLDict, kept as a member so read() can pick up
        //  changes to it on a live case reload.
        IOdictionary betaMLDict_;

        //- If true, write the wall-distance field this model actually used
        //  (this->y_, i.e. wallDist::New(mesh).y(), the same quantity
        //  SpalartAllmarasBeta writes as yWall under writeFeatures) as
        //  "yWall" at every solution write time. Off by default; used only
        //  to give an external comparison (tests/test_ml_injection.py) the
        //  exact wall distance this model used, rather than a Python-side
        //  geometric approximation of it, which is a distinct quantity.
        Switch writeFeatures_;

        //- Expanded path to the weights file (from betaMLDict).
        fileName weightsFile_;

        //- Relaxation between the previous beta and the ramped target.
        scalar relax_;

        //- Clip bounds on beta itself (not on the network's log-space
        //  output).
        scalar betaMin_;
        scalar betaMax_;

        //- Number of outer iterations over which beta ramps from 1 to the
        //  full network correction.
        label rampIters_;

        //- If > 0, stop updating beta once iter exceeds this many outer
        //  iterations (0 means never freeze).
        label freezeAfter_;

        //- 1-based indices into eta1..eta7 selecting, in order, which
        //  features feed the network's input layer. Its length must equal
        //  the network's declared number of inputs.
        labelList featureSet_;

        //- The network itself, loaded from weightsFile_.
        betaML::MLP mlp_;

        //- runTime_.timeIndex() at construction; iter = timeIndex() minus
        //  this, so the ramp and freeze counters are relative to when this
        //  solver invocation started, not to the case's absolute time.
        label startTimeIndex_;


    // Protected Member Functions

        //- (Re)parse betaMLDict into the members above and (re)load the
        //  network from weightsFile_. Called once from the constructor and
        //  again from read() if betaMLDict has changed on disk.
        void readBetaMLDict();

        //- Evaluate the network at every cell and fold the result into
        //  beta_ through the ramp and the relaxation described above.
        //  gradU, dTilda and Stilda are the same quantities correct() has
        //  already computed for this outer iteration; passed in rather
        //  than recomputed, exactly as SpalartAllmarasBeta::writeBetaFeatures
        //  does.
        void updateBeta
        (
            const volTensorField& gradU,
            const volScalarField& dTilda,
            const volScalarField& Stilda
        );


public:

    typedef typename BasicTurbulenceModel::alphaField alphaField;
    typedef typename BasicTurbulenceModel::rhoField rhoField;
    typedef typename BasicTurbulenceModel::transportModel transportModel;


    //- Runtime type information
    TypeName("SpalartAllmarasBetaML");


    // Constructors

        //- Construct from components
        SpalartAllmarasBetaML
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
    virtual ~SpalartAllmarasBetaML() = default;


    // Member Functions

        //- Re-read model coefficients (and betaMLDict) if they have changed
        virtual bool read();

        //- Correct nuTilda and related properties
        virtual void correct();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace RASModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "SpalartAllmarasBetaML.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
