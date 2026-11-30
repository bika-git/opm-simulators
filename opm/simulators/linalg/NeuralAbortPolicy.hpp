/*
  Copyright 2026 OPM Contributors.

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef OPM_NEURAL_ABORT_POLICY_HPP
#define OPM_NEURAL_ABORT_POLICY_HPP

#include <opm/common/OpmLog/OpmLog.hpp>
#include <opm/ml/ml_model.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace Opm {

/// Neural early-abort policy for timestep attempts.
///
/// Before each CPR-preconditioned linear solve it estimates the probability
/// that the current timestep attempt will end in a chop anyway.  Above the
/// threshold the solve's iteration budget is set to zero: the solve fails at
/// once and flow chops the timestep, instead of first spending the remaining
/// Newton iterations and a full maxiter failing solve.
///
/// The model (train_abort_policy.py) is an MLP in the binary format read by
/// Opm::ML::NNModel whose single output is the logit of that probability.  It
/// sees only what the linear solver knows; see ISTLSolver::abortFeatures().
///
/// An optional text file <model>.meta next to the model (written by
/// train_abort_policy.py) selects the inputs, one keyword per line, '#'
/// starts a comment:
///   residual l2|cnv    source of the five residual features (slots 9-13):
///                      l2 = 2-norm of the right-hand side over all local rows
///                      incl. overlap rows (rank-dependent), cnv = Flow's CNV
///                      measure (largest CNV over its strict tolerance, global)
///   layout i0 i1 ...   model input k is feature i_k (a model trained on a
///                      subset of the kNumFeatures features)
/// Without the file the model reads all kNumFeatures features in order with
/// the 2-norm residual, as before the file existed.  A file that cannot be
/// read as above, or a layout whose length differs from the model's input
/// width, disables the policy (with a warning) instead of feeding the model
/// wrong inputs.
class NeuralAbortPolicy {
public:
    static constexpr int kNumFeatures = 14;
    using Features = std::array<float, kNumFeatures>;

    /// Source of the five residual features (see ISTLSolver::abortFeatures()).
    enum class Residual {
        L2,   ///< 2-norm of the right-hand side, overlap rows included
        Cnv   ///< max CNV / strict tolerance (ISTLSolver::setNewtonConvergence())
    };

    NeuralAbortPolicy(const std::string& model_path, double threshold)
        : threshold_(threshold)
    {
        try {
            valid_ = model_.loadModel(model_path);
        } catch (const std::exception& e) {
            OpmLog::warning("NeuralAbortPolicy: failed to load model from '"
                            + model_path + "': " + e.what() + " — aborts disabled");
            valid_ = false;
        }
        if (!valid_)
            return;

        layout_.resize(kNumFeatures);
        std::iota(layout_.begin(), layout_.end(), 0);
        meta_path_ = model_path + ".meta";
        if (!loadMeta()) {
            valid_ = false;
            return;
        }
        // A model whose input width cannot be read from its header is used as
        // before (all features in order) unless a layout asks for another width.
        const int width = readModelInputSize(model_path);
        const int needed = static_cast<int>(layout_.size());
        if (width > 0 ? width != needed : needed != kNumFeatures) {
            OpmLog::warning("NeuralAbortPolicy: model " + model_path + " has "
                            + (width > 0 ? std::to_string(width) : std::string("an unknown number of"))
                            + " inputs but " + (has_meta_ ? "the layout in " + meta_path_ + " lists "
                                                          : "the policy provides ")
                            + std::to_string(needed) + " features — aborts disabled");
            valid_ = false;
        }
    }

    bool isLoaded() const { return valid_; }
    double threshold() const { return threshold_; }
    Residual residual() const { return residual_; }
    const std::vector<int>& layout() const { return layout_; }

    /// The inputs in use, for the log at load time.
    std::string describeInputs() const
    {
        std::string s = (residual_ == Residual::Cnv)
            ? "residual inputs from Flow's CNV (max CNV / strict tolerance)"
            : "residual inputs from the right-hand-side 2-norm (overlap rows included)";
        s += ", " + std::to_string(layout_.size()) + " inputs, layout";
        for (const int i : layout_)
            s += " " + std::to_string(i);
        s += has_meta_ ? " (from " + meta_path_ + ")" : " (no " + meta_path_ + ": defaults)";
        return s;
    }

    /// Probability that the current attempt will be chopped (0 without a model).
    double doomProbability(const Features& x) const
    {
        if (!valid_)
            return 0.0;
        const int n = static_cast<int>(layout_.size());
        Opm::ML::Tensor<float> in(n);
        for (int i = 0; i < n; ++i)
            in(i) = x[layout_[i]];
        Opm::ML::Tensor<float> out;
        if (!model_.apply(in, out) || out.data_.empty())
            return 0.0;
        return 1.0 / (1.0 + std::exp(-static_cast<double>(out.data_[0])));
    }

private:
    /// Read meta_path_ if it exists (no file: defaults, returns true).
    /// Returns false, after a warning, if the file cannot be used.
    bool loadMeta()
    {
        std::ifstream f(meta_path_);
        if (!f.is_open())
            return true;
        has_meta_ = true;
        std::string line;
        int lineno = 0;
        while (std::getline(f, line)) {
            ++lineno;
            std::istringstream ss(line);
            std::string key;
            if (!(ss >> key) || key[0] == '#')
                continue;
            if (key == "residual") {
                std::string value, extra;
                ss >> value;
                if (ss >> extra)
                    return metaError(lineno, "more than one value after 'residual'");
                if (value == "cnv")
                    residual_ = Residual::Cnv;
                else if (value == "l2")
                    residual_ = Residual::L2;
                else
                    return metaError(lineno, "unknown residual '" + value + "' (l2 or cnv)");
            }
            else if (key == "layout") {
                std::vector<int> idx;
                std::string tok;
                while (ss >> tok) {
                    int v = -1;
                    std::size_t used = 0;
                    try {
                        v = std::stoi(tok, &used);
                    } catch (const std::exception&) {
                        used = 0;
                    }
                    if (used != tok.size() || v < 0 || v >= kNumFeatures)
                        return metaError(lineno, "layout entry '" + tok + "' is not an index in 0.."
                                         + std::to_string(kNumFeatures - 1));
                    idx.push_back(v);
                }
                if (idx.empty())
                    return metaError(lineno, "empty layout");
                layout_ = idx;
            }
            else {
                return metaError(lineno, "unknown keyword '" + key + "'");
            }
        }
        return true;
    }

    bool metaError(const int lineno, const std::string& what) const
    {
        OpmLog::warning("NeuralAbortPolicy: " + meta_path_ + " line " + std::to_string(lineno)
                        + ": " + what + " — aborts disabled");
        return false;
    }

    /// Input width of the first dense layer of the binary model (0 if
    /// unreadable); format of export_binary_fallback in train_cpr_policy.py:
    /// [num_layers][layer type = 3 (dense)][input width] ...
    static int readModelInputSize(const std::string& path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open())
            return 0;
        auto u32 = [&f](unsigned int& v) {
            f.read(reinterpret_cast<char*>(&v), 4);
            return !f.fail();
        };
        unsigned int num_layers = 0, type = 0, in_dim = 0;
        if (!u32(num_layers) || num_layers == 0 || !u32(type) || type != 3 || !u32(in_dim))
            return 0;
        return static_cast<int>(in_dim);
    }

    mutable Opm::ML::NNModel<float> model_;
    bool valid_ = false;
    double threshold_;
    Residual residual_ = Residual::L2;
    std::vector<int> layout_;     ///< model input k = features[layout_[k]]
    std::string meta_path_;
    bool has_meta_ = false;
};

} // namespace Opm

#endif // OPM_NEURAL_ABORT_POLICY_HPP
