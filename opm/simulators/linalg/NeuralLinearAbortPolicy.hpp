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

#ifndef OPM_NEURAL_LINEAR_ABORT_POLICY_HPP
#define OPM_NEURAL_LINEAR_ABORT_POLICY_HPP

#include <opm/common/OpmLog/OpmLog.hpp>
#include <opm/ml/ml_model.hpp>

#include <algorithm>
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

/// Neural abort policy inside the linear solve.
///
/// A linear solve that misses Flow's relaxed tolerance at the iteration cap is
/// a failure: Flow throws and cuts the time step.  Such a solve still runs all
/// its iterations first.  After each convergence check of the Krylov solver
/// this policy estimates, from the residual history of the solve so far, the
/// probability that the solve will end as a failure, and above the threshold
/// it ends the solve at once.  ISTLSolver then reports the failure exactly as
/// it reports one at the cap.  A solve that is stopped rightly therefore
/// leaves the simulation unchanged: same cut, same retry, fewer iterations.
///
/// The model (train_linear_abort_policy.py) is an MLP in the binary format
/// read by Opm::ML::NNModel; its single output is the logit of the failure
/// probability.  An optional text file <model>.meta selects the inputs:
///   layout i0 i1 ...   model input k is feature i_k of features()
/// Without it the model reads all kNumFeatures features in order.
class NeuralLinearAbortPolicy
{
public:
    static constexpr int kNumFeatures = 13;
    using Features = std::array<float, kNumFeatures>;

    NeuralLinearAbortPolicy(const std::string& model_path, double threshold, int min_check)
        : threshold_(threshold)
        , min_check_(std::max(1, min_check))
    {
        try {
            valid_ = model_.loadModel(model_path);
        } catch (const std::exception& e) {
            OpmLog::warning("NeuralLinearAbortPolicy: failed to load model from '"
                            + model_path + "': " + e.what() + " — policy disabled");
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
        const int width = readModelInputSize(model_path);
        if (width > 0 && width != static_cast<int>(layout_.size())) {
            OpmLog::warning("NeuralLinearAbortPolicy: model " + model_path + " has "
                            + std::to_string(width) + " inputs but the layout lists "
                            + std::to_string(layout_.size()) + " — policy disabled");
            valid_ = false;
        }
    }

    bool isLoaded() const { return valid_; }
    double threshold() const { return threshold_; }
    int minCheck() const { return min_check_; }

    std::string describeInputs() const
    {
        std::string s = std::to_string(layout_.size()) + " inputs, layout";
        for (const int i : layout_)
            s += " " + std::to_string(i);
        s += has_meta_ ? " (from " + meta_path_ + ")" : " (no " + meta_path_ + ": all features)";
        return s;
    }

    /// The inputs after convergence check j = norms.size() - 1 (BiCGSTAB: half
    /// iterations, so j = 2k after k iterations).  rho_i = log10(norm_i /
    /// norm_0), clipped to [-8, 8].  \p max_checks is twice the iteration cap,
    /// \p relaxed Flow's relaxed linear tolerance, \p newton_iter the Newton
    /// iteration this solve belongs to, \p attempt_r0 the start residual of
    /// the first solve of the time-step attempt.
    ///   0  j / max_checks
    ///   1  rho_j                      2  rho_(j-1)     3  rho_(j-2)
    ///   4  rho_(j-3)                  5  rho_(j-4)     (rho_0 = 0 before the start)
    ///   6  min of rho so far          7  max of rho so far
    ///   8  (log10(relaxed) - rho_j) / (max_checks - j): the reduction per check
    ///      still needed to end as accepted
    ///   9  (rho_j - rho_(j-4)) / 4, the recent slope (over fewer checks if j < 4)
    ///  10  rho_j / j, the mean slope
    ///  11  newton_iter / 20
    ///  12  log10(norm_0 / attempt_r0), clipped to [-8, 8]: how the Newton
    ///      residual has moved since the attempt began
    static Features features(const std::vector<double>& norms, const int max_checks,
                             const double relaxed, const int newton_iter,
                             const double attempt_r0)
    {
        Features f{};
        const int j = static_cast<int>(norms.size()) - 1;
        if (j < 1 || !(norms[0] > 0.0))
            return f;
        auto rho = [&norms](const int i) {
            if (i <= 0)
                return 0.0;
            const double r = norms[i] / norms[0];
            if (!(r > 1e-8))
                return -8.0;
            return std::min(8.0, std::log10(r));
        };
        double lo = 0.0, hi = 0.0;
        for (int i = 1; i <= j; ++i) {
            const double r = rho(i);
            lo = std::min(lo, r);
            hi = std::max(hi, r);
        }
        const double now = rho(j);
        const int back = std::min(4, j);
        f[0] = static_cast<float>(double(j) / max_checks);
        f[1] = static_cast<float>(now);
        f[2] = static_cast<float>(rho(j - 1));
        f[3] = static_cast<float>(rho(j - 2));
        f[4] = static_cast<float>(rho(j - 3));
        f[5] = static_cast<float>(rho(j - 4));
        f[6] = static_cast<float>(lo);
        f[7] = static_cast<float>(hi);
        f[8] = static_cast<float>((std::log10(relaxed) - now) / std::max(1, max_checks - j));
        f[9] = static_cast<float>((now - rho(j - back)) / back);
        f[10] = static_cast<float>(now / j);
        f[11] = static_cast<float>(std::min(newton_iter, 20) / 20.0);
        f[12] = (attempt_r0 > 0.0)
            ? static_cast<float>(std::clamp(std::log10(norms[0] / attempt_r0), -8.0, 8.0))
            : 0.0f;
        return f;
    }

    /// Probability that the solve ends as a failure (0 without a model).
    double failureProbability(const Features& x) const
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

    /// Whether to end the solve now.  Never before check min_check_, never at
    /// the last check (the cap ends the solve there anyway), and never while
    /// the residual is below the relaxed tolerance, where a solve that ended
    /// now would be accepted.  \p prob receives the failure probability.
    bool stop(const std::vector<double>& norms, const int max_checks,
              const double relaxed, const int newton_iter, const double attempt_r0,
              double& prob) const
    {
        prob = 0.0;
        const int j = static_cast<int>(norms.size()) - 1;
        if (!valid_ || j < min_check_ || j >= max_checks || !(norms[0] > 0.0))
            return false;
        if (!(norms[j] >= relaxed * norms[0]))
            return false;
        prob = failureProbability(features(norms, max_checks, relaxed, newton_iter, attempt_r0));
        return prob > threshold_;
    }

private:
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
            if (key != "layout")
                return metaError(lineno, "unknown keyword '" + key + "'");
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
        return true;
    }

    bool metaError(const int lineno, const std::string& what) const
    {
        OpmLog::warning("NeuralLinearAbortPolicy: " + meta_path_ + " line " + std::to_string(lineno)
                        + ": " + what + " — policy disabled");
        return false;
    }

    /// Input width of the first dense layer of the binary model (0 if
    /// unreadable); same format as NeuralAbortPolicy's models.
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
    int min_check_;
    std::vector<int> layout_;     ///< model input k = features[layout_[k]]
    std::string meta_path_;
    bool has_meta_ = false;
};

} // namespace Opm

#endif // OPM_NEURAL_LINEAR_ABORT_POLICY_HPP
