/*---------------------------------------------------------------------------*\
    mlpEval.H  --  FIML project

    Header-only, dependency-free MLP forward pass and weights-file reader for
    the in-solver ML injection library (SpalartAllmarasBetaML). Deliberately
    has no OpenFOAM includes: it operates on plain std::vector<double> so it
    can be unit-tested outside the OpenFOAM build if ever needed, and so its
    text format can be read back by a plain Python script with no OpenFOAM
    Python bindings (tests/test_ml_injection.py does exactly that).

    File format (written by fiml.train, read by fiml.train --check):

        line 1            nLayers
        per layer (x nLayers), in order:
            nIn nOut
            nOut*nIn weights, row-major: W[o*nIn + i] multiplies input i
                into output o (i.e. output_o = sum_i W[o][i]*input_i + b[o])
            nOut biases
        final line (optional)   logClipMin logClipMax

    All numbers are whitespace/newline separated; the reader below tokenizes
    with the standard stream extraction operator, so exact line breaks do not
    matter, only the token order.

    Activation: tanh on every hidden layer, linear (identity) on the last
    layer (the 7-32-32-32-1 architecture). The network
    output is in log space; SpalartAllmarasBetaML applies the optional
    logClip from this file, then beta = clip(exp(out), betaMin, betaMax)
    with betaMin/betaMax coming from betaMLDict, not from this file.

    A network with every weight and bias set to exactly 0.0 produces
    out == 0.0 for every input, at every layer (0 in, 0*tanh(0)+0 propagated
    forward, tanh(0) == 0 exactly), so beta == exp(0) == 1 exactly: this is
    the identity network zero-weights equivalence test relies on.

License
    Copyright (C) 2026 Taimoor Amin
    This file is part of the FIML RANS separated-flows project. It is not
    copied from OpenFOAM, but it is compiled into the libraries that derive
    from OpenFOAM and is released under the same licence.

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

#ifndef mlpEval_H
#define mlpEval_H

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace Foam
{
namespace betaML
{

struct MLPLayer
{
    int nIn = 0;
    int nOut = 0;
    std::vector<double> W; // row-major, size nOut*nIn
    std::vector<double> b; // size nOut
};

class MLP
{
public:

    std::vector<MLPLayer> layers;
    double logClipMin = 0.0;
    double logClipMax = 0.0;
    bool hasLogClip = false;

    MLP() = default;

    //- Read a weights.txt file in the format documented above.
    static MLP readFile(const std::string& path)
    {
        std::ifstream in(path.c_str());
        if (!in)
        {
            throw std::runtime_error
            (
                "betaML::MLP::readFile: cannot open weights file " + path
            );
        }

        MLP mlp;

        int nLayers = 0;
        if (!(in >> nLayers) || nLayers <= 0)
        {
            throw std::runtime_error
            (
                "betaML::MLP::readFile: bad or missing nLayers in " + path
            );
        }

        mlp.layers.resize(nLayers);
        for (int l = 0; l < nLayers; ++l)
        {
            MLPLayer& layer = mlp.layers[l];
            if (!(in >> layer.nIn >> layer.nOut) || layer.nIn <= 0 || layer.nOut <= 0)
            {
                throw std::runtime_error
                (
                    "betaML::MLP::readFile: bad layer header at layer "
                  + std::to_string(l) + " in " + path
                );
            }

            layer.W.resize(static_cast<size_t>(layer.nOut)*layer.nIn);
            for (double& w : layer.W)
            {
                if (!(in >> w))
                {
                    throw std::runtime_error
                    (
                        "betaML::MLP::readFile: truncated weight matrix at "
                        "layer " + std::to_string(l) + " in " + path
                    );
                }
            }

            layer.b.resize(static_cast<size_t>(layer.nOut));
            for (double& bb : layer.b)
            {
                if (!(in >> bb))
                {
                    throw std::runtime_error
                    (
                        "betaML::MLP::readFile: truncated bias vector at "
                        "layer " + std::to_string(l) + " in " + path
                    );
                }
            }

            if (l > 0 && layer.nIn != mlp.layers[l - 1].nOut)
            {
                throw std::runtime_error
                (
                    "betaML::MLP::readFile: layer " + std::to_string(l)
                  + " nIn=" + std::to_string(layer.nIn)
                  + " does not match previous layer nOut="
                  + std::to_string(mlp.layers[l - 1].nOut) + " in " + path
                );
            }
        }

        // Optional trailing "logClipMin logClipMax" line. Its absence is not
        // an error: a network with no exported clip line is simply used
        // unclipped ahead of betaMLDict's own betaMin/betaMax.
        double lo = 0.0;
        double hi = 0.0;
        if (in >> lo >> hi)
        {
            mlp.logClipMin = lo;
            mlp.logClipMax = hi;
            mlp.hasLogClip = true;
        }

        return mlp;
    }

    //- Number of inputs the network expects (the first layer's nIn).
    int nInputs() const
    {
        return layers.empty() ? 0 : layers.front().nIn;
    }

    //- Forward pass: tanh on every hidden layer, linear on the last.
    //  Returns the single scalar output (the exported architecture is
    //  always ...->1,), already passed through the optional
    //  logClip if this file declared one.
    double forward(const std::vector<double>& x) const
    {
        std::vector<double> a = x;
        for (size_t l = 0; l < layers.size(); ++l)
        {
            const MLPLayer& layer = layers[l];
            std::vector<double> z(static_cast<size_t>(layer.nOut), 0.0);
            for (int o = 0; o < layer.nOut; ++o)
            {
                double s = layer.b[static_cast<size_t>(o)];
                const double* wrow = &layer.W[static_cast<size_t>(o)*layer.nIn];
                for (int i = 0; i < layer.nIn; ++i)
                {
                    s += wrow[i]*a[static_cast<size_t>(i)];
                }
                z[static_cast<size_t>(o)] = s;
            }

            const bool isLast = (l + 1 == layers.size());
            if (!isLast)
            {
                for (double& v : z)
                {
                    v = std::tanh(v);
                }
            }
            a.swap(z);
        }

        double out = a.empty() ? 0.0 : a.front();
        if (hasLogClip)
        {
            out = std::min(std::max(out, logClipMin), logClipMax);
        }
        return out;
    }
};

} // End namespace betaML
} // End namespace Foam

#endif

// ************************************************************************* //
