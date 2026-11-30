/*
  Copyright 2024 OPM Contributors.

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

#include <opm/simulators/linalg/NeuralCprPolicy.hpp>

#include <opm/common/OpmLog/OpmLog.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace Opm {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

// Binary model layout (export_binary_fallback in train_cpr_policy.py):
//   [num_layers : uint32]
//   [layer_type : uint32]  (3 = Dense)
//   [weights_rows : uint32]  ← input feature count
//   ...
// We read up to the first Dense layer and return weights_rows.
int NeuralCprPolicy::readModelInputSize(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open())
        return CprPolicyFeatures::kNumFeatures;

    auto readU32 = [&](unsigned int& v) {
        f.read(reinterpret_cast<char*>(&v), 4);
        return !f.fail();
    };

    unsigned int num_layers = 0;
    if (!readU32(num_layers) || num_layers == 0)
        return CprPolicyFeatures::kNumFeatures;

    // Scan layers until we hit the first Dense (type=3).
    // Activation layers (type=4) contain only 1 uint32; skip them.
    for (unsigned int i = 0; i < num_layers; ++i) {
        unsigned int layer_type = 0;
        if (!readU32(layer_type))
            break;
        if (layer_type == 3) {  // kDense
            unsigned int weights_rows = 0;
            if (readU32(weights_rows) && weights_rows > 0)
                return static_cast<int>(weights_rows);
            break;
        }
        if (layer_type == 4) {  // kActivation — skip its 1 uint32
            unsigned int dummy = 0;
            readU32(dummy);
        }
        // Scaling/UnScaling layers are not used by our models; stop scanning.
        else break;
    }
    return CprPolicyFeatures::kNumFeatures;
}

NeuralCprPolicy::NeuralCprPolicy(const std::string& model_path)
{
    if (model_path.empty())
        return;

    // NNModel::loadModel uses OPM_ERROR_IF which throws on file-open failure.
    try {
        valid_ = model_.loadModel(model_path);
    } catch (const std::exception& e) {
        OpmLog::warning("NeuralCprPolicy: failed to load model from '"
                        + model_path + "': " + std::string(e.what())
                        + " — using rule-based fallback");
        valid_ = false;
        return;
    }

    if (valid_) {
        model_input_size_ = readModelInputSize(model_path);
        const int nf = CprPolicyFeatures::kNumFeatures;
        OpmLog::info("NeuralCprPolicy: loaded model from " + model_path
                     + " (input=" + std::to_string(model_input_size_)
                     + "/" + std::to_string(nf) + " features"
                     + (model_input_size_ < nf ? ", older model — trailing features zeroed" : "")
                     + ")");
        if (model_input_size_ > nf) {
            OpmLog::warning("NeuralCprPolicy: model expects " + std::to_string(model_input_size_)
                            + " features but binary only provides " + std::to_string(nf)
                            + " — using rule-based fallback");
            valid_ = false;
        }
        // Explicit AMG input layout (train_cpr_amg_policy.py --features i,j,...).
        if (const char* env = std::getenv("OPM_NEURAL_CPR_AMG_FEATURES")) {
            std::stringstream ss(env);
            std::string tok;
            while (std::getline(ss, tok, ','))
                amg_features_.push_back(std::stoi(tok));
            if (static_cast<int>(amg_features_.size()) != model_input_size_) {
                OpmLog::warning("NeuralCprPolicy: OPM_NEURAL_CPR_AMG_FEATURES lists "
                                + std::to_string(amg_features_.size()) + " features but the model has "
                                + std::to_string(model_input_size_) + " inputs — ignored");
                amg_features_.clear();
            } else {
                OpmLog::info("NeuralCprPolicy: AMG input layout " + std::string(env));
            }
        }
        if (valid_)
            loadMeta(model_path + ".meta");
    }
}

// Metadata written next to a model by train_cpr_amg_policy.py, one keyword per
// line ('#' starts a comment), guard_points last:
//   layout i0 i1 ...                  input layout, indices into toArray()
//   guard_slots j0 j1 ...             slots the range guard measures
//   guard_mean m0 m1 ...              their training mean ...
//   guard_scale s0 s1 ...             ... and scale (standard deviation)
//   guard_threshold t                 largest accepted distance
//   guard_points n                    followed by n lines of standardised points
// OPM_NEURAL_CPR_GUARD=0 disables the guard.
void NeuralCprPolicy::loadMeta(const std::string& meta_path)
{
    std::ifstream f(meta_path);
    if (!f.is_open())
        return;

    std::vector<int> layout, slots;
    std::vector<double> mean, scale;
    std::vector<float> points;
    double threshold = -1.0;
    long npoints = -1;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "layout") {
            for (int v; ss >> v;) layout.push_back(v);
        } else if (key == "guard_slots") {
            for (int v; ss >> v;) slots.push_back(v);
        } else if (key == "guard_mean") {
            for (double v; ss >> v;) mean.push_back(v);
        } else if (key == "guard_scale") {
            for (double v; ss >> v;) scale.push_back(v);
        } else if (key == "guard_threshold") {
            ss >> threshold;
        } else if (key == "guard_points") {
            ss >> npoints;
            const long nvalues = npoints * static_cast<long>(slots.size());
            points.reserve(std::max(nvalues, 0L));
            double v;
            for (long k = 0; k < nvalues && (f >> v); ++k)
                points.push_back(static_cast<float>(v));
            break;
        }
    }

    const int nf = CprPolicyFeatures::kNumFeatures;
    if (!layout.empty()) {
        const bool fits = static_cast<int>(layout.size()) == model_input_size_
            && std::all_of(layout.begin(), layout.end(), [nf](int i) { return i >= 0 && i < nf; });
        if (!fits) {
            OpmLog::warning("NeuralCprPolicy: the layout in " + meta_path + " does not fit the model ("
                            + std::to_string(model_input_size_) + " inputs, "
                            + std::to_string(nf) + " features in this build) — model disabled");
            valid_ = false;
            return;
        }
        layout_ = layout;
        std::string s;
        for (int i : layout_) s += " " + std::to_string(i);
        OpmLog::info("NeuralCprPolicy: input layout from " + meta_path + ":" + s);
        if (!amg_features_.empty()) {
            OpmLog::warning("NeuralCprPolicy: OPM_NEURAL_CPR_AMG_FEATURES ignored, the model has its own layout");
            amg_features_.clear();
        }
    }

    if (slots.empty())
        return;
    const std::size_t dim = slots.size();
    const bool guard_ok = mean.size() == dim && scale.size() == dim && threshold > 0.0
        && npoints > 0 && points.size() == static_cast<std::size_t>(npoints) * dim
        && std::all_of(slots.begin(), slots.end(), [nf](int i) { return i >= 0 && i < nf; })
        && std::all_of(scale.begin(), scale.end(), [](double s) { return s > 0.0; });
    if (!guard_ok) {
        OpmLog::warning("NeuralCprPolicy: incomplete range guard in " + meta_path + " — model disabled");
        valid_ = false;
        return;
    }
    guard_slots_ = slots;
    guard_mean_ = mean;
    guard_scale_ = scale;
    guard_points_ = std::move(points);
    guard_threshold_ = threshold;
    const char* env = std::getenv("OPM_NEURAL_CPR_GUARD");
    guard_enabled_ = !(env && std::string(env) == "0");
    std::string s;
    for (int i : guard_slots_) s += " " + std::to_string(i);
    OpmLog::info("NeuralCprPolicy: range guard " + std::string(guard_enabled_ ? "on" : "off (OPM_NEURAL_CPR_GUARD=0)")
                 + ", " + std::to_string(npoints) + " training points over slots" + s
                 + ", threshold " + std::to_string(guard_threshold_));
}

double NeuralCprPolicy::guardDistance(const std::array<float, CprPolicyFeatures::kNumFeatures>& arr) const
{
    const std::size_t dim = guard_slots_.size();
    std::vector<double> z(dim);
    for (std::size_t j = 0; j < dim; ++j)
        z[j] = (arr[guard_slots_[j]] - guard_mean_[j]) / guard_scale_[j];
    double best = std::numeric_limits<double>::infinity();
    const std::size_t n = guard_points_.size() / dim;
    for (std::size_t i = 0; i < n; ++i) {
        const float* p = &guard_points_[i * dim];
        double s = 0.0;
        for (std::size_t j = 0; j < dim && s < best; ++j) {
            const double d = z[j] - p[j];
            s += d * d;
        }
        best = std::min(best, s);
    }
    return std::sqrt(best);
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

bool NeuralCprPolicy::scores(const CprPolicyFeatures& feat,
                             std::vector<float>& out) const
{
    if (!valid_)
        return false;

    auto arr = feat.toArray();
    Opm::ML::Tensor<float> in(model_input_size_);
    for (int i = 0; i < model_input_size_; ++i)
        in(i) = arr[i];

    Opm::ML::Tensor<float> res;
    if (!model_.apply(in, res) || static_cast<int>(res.data_.size()) < 24)
        return false;
    out.assign(res.data_.begin(), res.data_.begin() + 24);

    // Forbidden labels get -inf so they are never selected by argmax or
    // included in the softmax normalisation sum.
    for (int i = 0; i < 24; ++i) {
        if (forbidden_mask_ & (1u << i))
            out[i] = -std::numeric_limits<float>::infinity();
    }
    return true;
}

CprPolicyAction NeuralCprPolicy::predict(const CprPolicyFeatures& feat,
                                          float* out_confidence) const
{
    std::vector<float> out;
    if (!scores(feat, out)) {
        if (out_confidence) *out_confidence = 1.0f;
        return ruleBasedPredict(feat);
    }

    if (out_confidence) {
        // Softmax over allowed logits only, numerically stable.
        const auto* d = out.data();
        float max_l = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 24; ++i)
            if (std::isfinite(d[i])) max_l = std::max(max_l, d[i]);
        float sum = 0.f;
        for (int i = 0; i < 24; ++i)
            if (std::isfinite(d[i])) sum += std::exp(d[i] - max_l);
        const int best = static_cast<int>(
            std::max_element(d, d + 24) - d);
        *out_confidence = (sum > 0.f) ? std::exp(d[best] - max_l) / sum : 1.0f;
    }

    return decodeLogits(out);
}

int NeuralCprPolicy::chooseAnchored(const CprPolicyFeatures& feat, int anchor,
                                    float min_gain, float* out_gain) const
{
    if (out_gain) *out_gain = 0.0f;
    std::vector<float> out;
    if (isForbidden(anchor) || !scores(feat, out))
        return anchor;

    // Outputs are -log(cost): the gain of the best label over the anchor is
    // log(cost_anchor / cost_best).
    const int best = static_cast<int>(
        std::max_element(out.begin(), out.end()) - out.begin());
    const float gain = out[best] - out[anchor];
    if (out_gain) *out_gain = gain;
    return (std::isfinite(gain) && gain > min_gain) ? best : anchor;
}

std::pair<int, int> NeuralCprPolicy::chooseAmgAnchored(const CprPolicyFeatures& feat,
                                                       float min_gain, float* out_gain,
                                                       bool* out_outside,
                                                       double* out_guard_distance) const
{
    if (out_gain) *out_gain = 0.0f;
    if (out_outside) *out_outside = false;
    if (out_guard_distance) *out_guard_distance = 0.0;
    if (!valid_)
        return {0, 0};

    // No forbidden-label mask here: the outputs are AMG parameter levels.
    auto arr = feat.toArray();

    // Range guard: away from the training points the model extrapolates, so
    // keep the defaults there.
    if (guard_enabled_) {
        const double dist = guardDistance(arr);
        if (out_guard_distance) *out_guard_distance = dist;
        if (!(dist <= guard_threshold_)) {
            if (out_outside) *out_outside = true;
            return {0, 0};
        }
    }

    Opm::ML::Tensor<float> in(model_input_size_);
    for (int i = 0; i < model_input_size_; ++i)
        in(i) = arr[!layout_.empty() ? layout_[i]
                    : amg_features_.empty() ? amgFeatureIndex(model_input_size_, i)
                    : amg_features_[i]];
    Opm::ML::Tensor<float> res;
    const auto nd = static_cast<int>(kAmgDamping.size());
    const auto nt = static_cast<int>(kAmgCoarsenTarget.size());
    if (!model_.apply(in, res) || static_cast<int>(res.data_.size()) < nd + nt)
        return {0, 0};

    // nd * nt outputs: one score per combination (captures interactions);
    // nd + nt outputs: additive per-parameter scores.
    const auto& o = res.data_;
    const bool joint = static_cast<int>(o.size()) >= nd * nt;
    const auto score = [&](int d, int t) { return joint ? o[d * nt + t] : o[d] + o[nd + t]; };
    const float anchor = score(0, 0);
    std::pair<int, int> best{0, 0};
    float bestScore = anchor;
    for (int d = 0; d < nd; ++d) {
        for (int t = 0; t < nt; ++t) {
            const float s = score(d, t);
            if (s > bestScore) {
                bestScore = s;
                best = {d, t};
            }
        }
    }
    const float gain = bestScore - anchor;
    if (out_gain) *out_gain = gain;
    return (std::isfinite(gain) && gain > min_gain) ? best : std::pair<int, int>{0, 0};
}

CprPolicyAction NeuralCprPolicy::decodeLogits(const std::vector<float>& logits)
{
    // Forbidden labels have been set to -inf before this call.
    const auto best = std::max_element(logits.begin(), logits.begin() + 24);
    return actionFromLabel(static_cast<int>(std::distance(logits.begin(), best)));
}

CprPolicyAction NeuralCprPolicy::actionFromLabel(int idx)
{
    // Joint 3×2×2×2 = 24-way output.
    // Index i encodes: dec = i/8, cprw = (i/4)%2, fine = (i/2)%2, coarse = i%2
    const int dec    = idx / 8;
    const int cprw   = (idx / 4) % 2;
    const int fine   = (idx / 2) % 2;
    const int coarse = idx % 2;

    CprPolicyAction act;
    switch (dec) {
    case 0:  act.weight_type = CprWeightType::QuasiIMPES;        break;
    case 1:  act.weight_type = CprWeightType::TrueIMPES;         break;
    default: act.weight_type = CprWeightType::TrueIMPESAnalytic; break;
    }
    act.use_cprw        = (cprw   == 1);
    act.fine_smoother   = (fine   == 0) ? CprSmoother::ParOverILU0 : CprSmoother::DILU;
    act.coarse_smoother = (coarse == 0) ? CprSmoother::ILU0        : CprSmoother::DILU;
    return act;
}

CprPolicyAction NeuralCprPolicy::ruleBasedPredict(const CprPolicyFeatures& feat)
{
    CprPolicyAction act;
    act.use_cprw        = true;
    act.coarse_smoother = CprSmoother::ILU0;

    const bool slowConv = (feat.nl_iteration > 0 && feat.nl_residual_reduce > 0.5);
    const bool manyIter = (feat.nl_iteration >= 4);

    if (slowConv || manyIter) {
        // Struggling to converge — use the most robust (expensive) config.
        act.weight_type   = CprWeightType::TrueIMPES;
        act.fine_smoother = CprSmoother::DILU;
    } else if (feat.nl_iteration == 0) {
        // First Newton step: prefer cheap weight computation and smoother setup.
        act.weight_type   = CprWeightType::QuasiIMPES;
        act.fine_smoother = CprSmoother::ParOverILU0;
    } else {
        // Mid-convergence: balanced choice.
        act.weight_type   = CprWeightType::QuasiIMPES;
        act.fine_smoother = CprSmoother::DILU;
    }
    return act;
}

// ---------------------------------------------------------------------------
// PropertyTree helpers
// ---------------------------------------------------------------------------

PropertyTree NeuralCprPolicy::configToPropertyTree(const CprPolicyAction& act,
                                                    double tol, int maxiter)
{
    using namespace std::string_literals;
    PropertyTree prm;

    prm.put("maxiter",   maxiter);
    prm.put("tol",       tol);
    prm.put("verbosity", 0);
    prm.put("solver",    "bicgstab"s);

    prm.put("preconditioner.type",             act.use_cprw ? "cprw"s : "cpr"s);
    // Matches setupCPRW() (the flow default): well weights off.
    prm.put("preconditioner.use_well_weights", "false"s);
    prm.put("preconditioner.add_wells",        act.use_cprw ? "true"s : "false"s);
    prm.put("preconditioner.weight_type",      weightTypeStr(act.weight_type));
    prm.put("preconditioner.pre_smooth",       0);
    prm.put("preconditioner.post_smooth",      1);
    prm.put("preconditioner.finesmoother.type",       fineSmootherStr(act.fine_smoother));
    prm.put("preconditioner.finesmoother.relaxation", 1.0);
    prm.put("preconditioner.verbosity",        0);
    prm.put("preconditioner.coarsesolver.maxiter",   1);
    prm.put("preconditioner.coarsesolver.tol",       1e-1);
    prm.put("preconditioner.coarsesolver.solver",    "loopsolver"s);
    prm.put("preconditioner.coarsesolver.verbosity", 0);

    const std::string amg = "preconditioner.coarsesolver.preconditioner.";
    prm.put(amg + "type",                "amg"s);
    prm.put(amg + "smoother",            coarseSmootherStr(act.coarse_smoother));
    prm.put(amg + "alpha",               0.333333333333);
    prm.put(amg + "relaxation",          1.0);
    prm.put(amg + "iterations",          1);
    prm.put(amg + "coarsenTarget",       1200);
    prm.put(amg + "pre_smooth",          1);
    prm.put(amg + "post_smooth",         1);
    prm.put(amg + "beta",                0.0);
    prm.put(amg + "verbosity",           0);
    prm.put(amg + "maxlevel",            15);
    prm.put(amg + "skip_isolated",       0);
    prm.put(amg + "accumulate",          1);
    prm.put(amg + "prolongationdamping", 1.0);
    prm.put(amg + "maxdistance",         2);
    prm.put(amg + "maxconnectivity",     15);
    prm.put(amg + "maxaggsize",          6);
    prm.put(amg + "minaggsize",          4);
    return prm;
}

void NeuralCprPolicy::updatePropertyTreeInPlace(const CprPolicyAction& act,
                                                 const CprPolicyAction& prev,
                                                 PropertyTree& prm)
{
    if (act.weight_type != prev.weight_type)
        prm.put("preconditioner.weight_type", weightTypeStr(act.weight_type));
    if (act.fine_smoother != prev.fine_smoother)
        prm.put("preconditioner.finesmoother.type", fineSmootherStr(act.fine_smoother));
    if (act.coarse_smoother != prev.coarse_smoother)
        prm.put("preconditioner.coarsesolver.preconditioner.smoother",
                coarseSmootherStr(act.coarse_smoother));
}

// ---------------------------------------------------------------------------
// String helpers
// ---------------------------------------------------------------------------

std::string NeuralCprPolicy::weightTypeStr(CprWeightType w)
{
    switch (w) {
    case CprWeightType::QuasiIMPES:        return "quasiimpes";
    case CprWeightType::TrueIMPES:         return "trueimpes";
    case CprWeightType::TrueIMPESAnalytic: return "trueimpesanalytic";
    }
    return "trueimpes";
}

std::string NeuralCprPolicy::fineSmootherStr(CprSmoother s)
{
    return (s == CprSmoother::DILU) ? "dilu" : "paroverilu0";
}

std::string NeuralCprPolicy::coarseSmootherStr(CprSmoother s)
{
    return (s == CprSmoother::DILU) ? "dilu" : "ilu0";
}

} // namespace Opm
