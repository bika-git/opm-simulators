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

#ifndef OPM_NEURAL_CPR_POLICY_HPP
#define OPM_NEURAL_CPR_POLICY_HPP

#include <opm/simulators/linalg/CprPolicyAction.hpp>
#include <opm/simulators/linalg/CprPolicyFeatures.hpp>
#include <opm/simulators/linalg/PropertyTree.hpp>
#include <opm/ml/ml_model.hpp>

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace Opm {

/// Neural CPR policy backed by the OPM Kerasify ML framework.
///
/// Two operating modes:
///   MLP inference  — when a valid Kerasify model file is loaded
///                    (isLoaded() == true).  Runs a 14→32→16→24 MLP via
///                    Opm::ML::NNModel<float>.
///   Rule-based     — deterministic heuristic based on Newton iteration
///                    index and residual reduction ratio; no file I/O.
///
/// The model file is produced by the companion Python export script using
/// opm-common's opm.ml.ml_tools.kerasify.export_model().
///
/// MLP architecture: Dense(14→32, relu) → Dense(32→16, relu) → Dense(16→24, linear)
///
/// Output: 24 logits over the joint 3×2×2×2 action space.
/// Decode: argmax index i → dec=i/8, cprw=(i/4)%2, fine=(i/2)%2, coarse=i%2
class NeuralCprPolicy {
public:
    /// Construct.  If model_path is empty or the file cannot be loaded,
    /// falls back to rule-based prediction (isLoaded() == false).
    explicit NeuralCprPolicy(const std::string& model_path = "");

    ~NeuralCprPolicy() = default;

    NeuralCprPolicy(const NeuralCprPolicy&)            = delete;
    NeuralCprPolicy& operator=(const NeuralCprPolicy&) = delete;

    bool isLoaded() const { return valid_; }

    /// Forbid a label index (0–23) from ever being selected by predict().
    /// When the model's top logit falls on a forbidden label, the next highest
    /// non-forbidden label is returned instead.  Safe to call multiple times.
    void forbidLabel(int label)
    {
        if (label >= 0 && label < 24)
            forbidden_mask_ |= (1u << label);
    }

    /// Predict the best CPR configuration for the given features.
    /// If \p out_confidence is non-null it receives the softmax probability of
    /// the top label (0–1).  Rule-based mode always writes 1.0.
    /// Forbidden labels (see forbidLabel()) are never returned.
    CprPolicyAction predict(const CprPolicyFeatures& feat,
                            float* out_confidence = nullptr) const;

    /// Cost-model mode (models from train_cpr_cost.py exported with tau=1,
    /// whose outputs are -log(cost) per label).  Returns the cheapest allowed
    /// label if it is predicted to beat \p anchor by more than \p min_gain
    /// (in log-cost, 0.05 ≈ 5 %), otherwise \p anchor.  If \p out_gain is
    /// non-null it receives the predicted log-cost gain of the cheapest label
    /// over the anchor.  Without a loaded model the anchor is returned.
    int chooseAnchored(const CprPolicyFeatures& feat, int anchor,
                       float min_gain, float* out_gain = nullptr) const;

    /// AMG-parameter mode (train_cpr_amg_policy.py): -log cost scores for the
    /// prolongation damping levels kAmgDamping and the coarsening target levels
    /// kAmgCoarsenTarget, either one per combination (3 x 3 outputs, damping
    /// major) or additive per parameter (3 + 3).  Returns the (damping, target)
    /// level pair with the highest score if it beats the default pair (0, 0) by
    /// more than \p min_gain in log-cost, otherwise (0, 0).  \p out_gain
    /// receives that predicted gain.
    ///
    /// With a range guard (see loadMeta()) the defaults are returned without
    /// consulting the model when the state is farther from every training
    /// point than the guard's threshold; \p out_outside is then set to true.
    /// \p out_guard_distance receives that distance (0 without a guard).
    std::pair<int, int> chooseAmgAnchored(const CprPolicyFeatures& feat, float min_gain,
                                          float* out_gain = nullptr,
                                          bool* out_outside = nullptr,
                                          double* out_guard_distance = nullptr) const;

    /// True if a range guard was loaded and is enabled.
    bool hasGuard() const { return guard_enabled_; }
    static constexpr std::array<double, 3> kAmgDamping{1.0, 1.3, 1.6};
    static constexpr std::array<int, 3> kAmgCoarsenTarget{1200, 600, 300};
    /// Reduced input layouts of the AMG model (AMG_LAYOUTS in
    /// train_cpr_amg_policy.py), recognised by the model's input count.  Returns
    /// the index into CprPolicyFeatures::toArray() of input \p i; models of any
    /// other input size read the leading features.
    static int amgFeatureIndex(int n_inputs, int i)
    {
        // 5: dt_ratio, nl_residual_norm, nl_residual_reduce, diag_dominance, num_cells_log
        static constexpr std::array<int, 5> k5{1, 2, 3, 6, 10};
        // 6: dt_days, dt_ratio, nl_residual_norm (wide log scale, slot 20),
        //    nl_residual_reduce, nl_iteration, prev_linsolver_iters: state
        //    only, no diag_dominance and no problem descriptor
        static constexpr std::array<int, 6> k6{0, 1, 20, 3, 4, 7};
        // 7: the six-input layout plus diag_dominance on the log scale (slot
        //    19, ratio of sums over all owned rows) before prev_linsolver_iters.
        //    The earlier hand-picked seven-input layout 0,1,2,3,4,7,10 (with
        //    num_cells_log) now needs OPM_NEURAL_CPR_AMG_FEATURES.
        static constexpr std::array<int, 7> k7{0, 1, 20, 3, 4, 19, 7};
        static constexpr std::array<int, 8> k8{0, 1, 2, 5, 6, 7, 10, 11};
        static constexpr std::array<int, 9> k9{0, 2, 3, 5, 6, 7, 9, 10, 11};
        static constexpr std::array<int, 10> k10{0, 1, 2, 3, 4, 5, 6, 7, 10, 11};
        switch (n_inputs) {
        case 5:  return k5[i];
        case 6:  return k6[i];
        case 7:  return k7[i];
        case 8:  return k8[i];
        case 9:  return k9[i];
        case 10: return k10[i];
        default: return i;
        }
    }

    bool isForbidden(int label) const
    {
        return label < 0 || label >= 24 || (forbidden_mask_ & (1u << label));
    }

    /// Decode a joint label 0–23 (dec*8 + cprw*4 + fine*2 + coarse).
    static CprPolicyAction actionFromLabel(int label);

    /// Build a complete PropertyTree mirroring setupCPRW() in
    /// setupPropertyTree.cpp, accepted by FlexibleSolver without modification.
    static PropertyTree configToPropertyTree(const CprPolicyAction& act,
                                             double tol     = 0.005,
                                             int    maxiter = 20);

    /// Patch only the 1–3 fields that changed; avoids a full 30-node ptree rebuild.
    /// Precondition: act.use_cprw == prev.use_cprw.
    static void updatePropertyTreeInPlace(const CprPolicyAction& act,
                                          const CprPolicyAction& prev,
                                          PropertyTree& prm);

    static std::string weightTypeStr(CprWeightType w);
    static std::string fineSmootherStr(CprSmoother s);
    static std::string coarseSmootherStr(CprSmoother s);

private:
    mutable Opm::ML::NNModel<float> model_;
    bool     valid_            = false;
    int      model_input_size_ = CprPolicyFeatures::kNumFeatures;
    uint32_t forbidden_mask_   = 0;  ///< bitmask of labels never to select
    /// Explicit AMG input layout from OPM_NEURAL_CPR_AMG_FEATURES (comma-separated
    /// indices into toArray()); empty = layout by input count (amgFeatureIndex).
    std::vector<int> amg_features_;

    // From <model>.meta (train_cpr_amg_policy.py), if present:
    /// Input layout of the model (indices into toArray()); overrides
    /// amg_features_ and amgFeatureIndex().
    std::vector<int> layout_;
    /// Range guard: the slots it measures, their training mean and scale, the
    /// standardised training points (row-major, guard_slots_.size() per point)
    /// and the largest accepted distance to the nearest of them.
    std::vector<int> guard_slots_;
    std::vector<double> guard_mean_;
    std::vector<double> guard_scale_;
    std::vector<float> guard_points_;
    double guard_threshold_ = 0.0;
    bool guard_enabled_ = false;

    /// Read <model>.meta.  Invalidates the model if its layout does not fit.
    void loadMeta(const std::string& meta_path);

    /// Distance from \p arr to the nearest training point of the guard.
    double guardDistance(const std::array<float, CprPolicyFeatures::kNumFeatures>& arr) const;

    /// Read the input feature count from the first Dense layer of a binary model file.
    /// Returns CprPolicyFeatures::kNumFeatures on any parse failure.
    static int readModelInputSize(const std::string& path);

    /// Run the MLP; forbidden labels are set to -inf.  False on failure.
    bool scores(const CprPolicyFeatures& feat, std::vector<float>& out) const;

    static CprPolicyAction ruleBasedPredict(const CprPolicyFeatures& feat);
    static CprPolicyAction decodeLogits(const std::vector<float>& logits);
};

} // namespace Opm

#endif // OPM_NEURAL_CPR_POLICY_HPP
