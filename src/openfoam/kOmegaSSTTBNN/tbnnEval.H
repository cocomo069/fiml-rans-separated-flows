/*---------------------------------------------------------------------------*\
    tbnnEval.H: header-only, OpenFOAM-free tensor basis neural network
    evaluator and weights-file reader for kOmegaSSTTBNN.

    Same design as src/openfoam/SpalartAllmarasBetaML/mlpEval.H (plain
    std::vector<double>, no OpenFOAM includes, a text format a plain Python
    script reads back), extended to a multi-output network with input
    standardisation, an input clip and fixed basis scales. mlpEval.H is not
    reused because its forward pass returns the first output only and
    hard-codes tanh.

    File format (whitespace separated tokens; line breaks do not matter):

        TBNN 1                               magic and format version
        nInv nBasis activation leak          e.g. 2 3 leakyrelu 0.1
        mu_1 .. mu_nInv                      invariant means (training cells)
        sigma_1 .. sigma_nInv                invariant standard deviations
        clipLo clipHi                        clip on the standardised inputs
        s_1 .. s_nBasis                      fixed basis scales
        nLayers
        per layer: nIn nOut, then nOut*nIn weights row-major
                   (W[o*nIn + i] multiplies input i into output o), then nOut biases

    Evaluation, per cell:
        x_i = clip((I_i - mu_i)/sigma_i, clipLo, clipHi)
        hidden layers: z = W a + b, activation (leaky ReLU with slope leak, or tanh)
        last layer:    linear, g_n (n = 1..nBasis)
    The model assembles b = sum_n g_n s_n T_n itself (kOmegaSSTTBNN.C), and the
    Python side (src/fiml/tbnn.py, eval_tbnn) does the same operations.

    Read checks: header and version, nInv and nBasis positive, a known
    activation, sigma > 0, clipLo < clipHi, every value finite, layer sizes
    chained, first nIn == nInv, last nOut == nBasis, no trailing tokens.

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

#ifndef tbnnEval_H
#define tbnnEval_H

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace Foam
{
namespace tbnn
{

struct Layer
{
    int nIn = 0;
    int nOut = 0;
    std::vector<double> W;  // row-major, nOut*nIn
    std::vector<double> b;  // nOut
};


struct TBNN
{
    int nInv = 0;
    int nBasis = 0;
    std::string activation;
    double leak = 0.0;
    bool isTanh = false;
    std::vector<double> mu;
    std::vector<double> sigma;
    double clipLo = 0.0;
    double clipHi = 0.0;
    std::vector<double> basisScale;
    std::vector<Layer> layers;

    bool valid() const
    {
        return !layers.empty();
    }

    static TBNN readFile(const std::string& path)
    {
        std::ifstream in(path.c_str());
        if (!in)
        {
            throw std::runtime_error
            (
                "tbnn::TBNN::readFile: cannot open weights file " + path
            );
        }

        auto fail = [&path](const std::string& what)
        {
            throw std::runtime_error
            (
                "tbnn::TBNN::readFile: " + what + " in " + path
            );
        };

        auto readD = [&in, &fail](const std::string& what)
        {
            double v = 0.0;
            if (!(in >> v))
            {
                fail("truncated or unreadable value (" + what + ")");
            }
            if (!std::isfinite(v))
            {
                fail("non-finite value (" + what + ")");
            }
            return v;
        };

        TBNN net;

        std::string magic;
        int version = 0;
        if (!(in >> magic >> version) || magic != "TBNN" || version != 1)
        {
            fail("expected header 'TBNN 1'");
        }

        if (!(in >> net.nInv >> net.nBasis >> net.activation))
        {
            fail("bad line 'nInv nBasis activation leak'");
        }
        if (net.nInv <= 0 || net.nBasis <= 0)
        {
            fail("nInv and nBasis must be positive");
        }
        if (net.activation == "leakyrelu")
        {
            net.isTanh = false;
        }
        else if (net.activation == "tanh")
        {
            net.isTanh = true;
        }
        else
        {
            fail("unknown activation '" + net.activation + "'");
        }
        net.leak = readD("leak");

        net.mu.resize(net.nInv);
        for (double& v : net.mu) v = readD("mu");
        net.sigma.resize(net.nInv);
        for (double& v : net.sigma)
        {
            v = readD("sigma");
            if (!(v > 0.0)) fail("sigma must be positive");
        }
        net.clipLo = readD("clipLo");
        net.clipHi = readD("clipHi");
        if (!(net.clipLo < net.clipHi)) fail("clipLo must be below clipHi");
        net.basisScale.resize(net.nBasis);
        for (double& v : net.basisScale) v = readD("basis scale");

        int nLayers = 0;
        if (!(in >> nLayers) || nLayers <= 0)
        {
            fail("bad or missing nLayers");
        }
        net.layers.resize(nLayers);
        for (int l = 0; l < nLayers; ++l)
        {
            Layer& L = net.layers[l];
            if (!(in >> L.nIn >> L.nOut) || L.nIn <= 0 || L.nOut <= 0)
            {
                fail("bad layer header at layer " + std::to_string(l));
            }
            const int expectIn = (l == 0) ? net.nInv : net.layers[l - 1].nOut;
            if (L.nIn != expectIn)
            {
                fail
                (
                    "layer " + std::to_string(l) + " nIn=" + std::to_string(L.nIn)
                  + " does not match " + std::to_string(expectIn)
                );
            }
            L.W.resize(static_cast<size_t>(L.nOut)*L.nIn);
            for (double& v : L.W) v = readD("weight, layer " + std::to_string(l));
            L.b.resize(static_cast<size_t>(L.nOut));
            for (double& v : L.b) v = readD("bias, layer " + std::to_string(l));
        }
        if (net.layers.back().nOut != net.nBasis)
        {
            fail("last layer nOut does not equal nBasis");
        }

        std::string extra;
        if (in >> extra)
        {
            fail("trailing token '" + extra + "'");
        }

        return net;
    }

    //- Standardise and clip the invariants; returns true if any input was clipped
    bool inputs(const double* inv, double* x) const
    {
        bool clipped = false;
        for (int i = 0; i < nInv; ++i)
        {
            double v = (inv[i] - mu[i])/sigma[i];
            if (v < clipLo)
            {
                v = clipLo;
                clipped = true;
            }
            else if (v > clipHi)
            {
                v = clipHi;
                clipped = true;
            }
            x[i] = v;
        }
        return clipped;
    }

    //- Forward pass from standardised inputs x (nInv) to coefficients g (nBasis)
    void forward(const double* x, double* g) const
    {
        std::vector<double> a(x, x + nInv);
        std::vector<double> z;
        for (size_t l = 0; l < layers.size(); ++l)
        {
            const Layer& L = layers[l];
            z.assign(static_cast<size_t>(L.nOut), 0.0);
            for (int o = 0; o < L.nOut; ++o)
            {
                double s = L.b[static_cast<size_t>(o)];
                const double* w = &L.W[static_cast<size_t>(o)*L.nIn];
                for (int i = 0; i < L.nIn; ++i)
                {
                    s += w[i]*a[static_cast<size_t>(i)];
                }
                z[static_cast<size_t>(o)] = s;
            }
            if (l + 1 < layers.size())
            {
                for (double& v : z)
                {
                    v = isTanh ? std::tanh(v) : (v >= 0.0 ? v : leak*v);
                }
            }
            a.swap(z);
        }
        for (int n = 0; n < nBasis; ++n)
        {
            g[n] = a[static_cast<size_t>(n)];
        }
    }
};

} // End namespace tbnn
} // End namespace Foam

#endif

// ************************************************************************* //
