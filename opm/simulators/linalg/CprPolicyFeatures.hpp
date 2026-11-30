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

#ifndef OPM_CPR_POLICY_FEATURES_HPP
#define OPM_CPR_POLICY_FEATURES_HPP

#include <algorithm>
#include <array>
#include <cmath>

namespace Opm {

/// Scalar features describing the linear system and Newton state at the
/// moment ISTLSolver::prepare() is called.
///
/// toArray() maps slots 0-20 to approximately [0, 1] with log transforms and
/// clamping, and returns slots 21-27 as plain log10 values.  The Python
/// mirror is normalise() in doc/neural_cpr/train_cpr_policy.py.
struct CprPolicyFeatures {
    double dt_days              = 1.0;  ///< current timestep in days
    double dt_ratio             = 1.0;  ///< dt / prev_dt  (1.0 on the first step)
    /// L2 norm of the assembled right-hand side over all local rows of all
    /// ranks, overlap rows included.  Their entries do not converge, so in a
    /// parallel run the norm has a floor that depends on the partitioning;
    /// see nl_residual_norm_owned.
    double nl_residual_norm     = 1.0;
    /// nl_residual_norm / its value at the previous linear solve (the previous
    /// Newton iteration within a timestep; at Newton iteration 0 the last solve
    /// of the previous attempt).  1.0 on the first solve.
    double nl_residual_reduce   = 1.0;
    double nl_iteration         = 0.0;  ///< Newton iteration index (0-based)
    double nnz_per_row          = 7.0;  ///< average non-zeros per block row (cached)
    double diag_dominance       = 1.0;  ///< sum_i ||a_ii||_F / sum_i sum_{j≠i} ||a_ij||_F over all owned rows, all ranks
    double prev_linsolver_iters = 0.0;  ///< Krylov iterations in the previous solve
    double prev_solve_failed    = 0.0;  ///< 1.0 if the previous linear solve failed
    double time_elapsed_frac    = 0.0;  ///< simulator.time() / simulator.endTime()
    double num_cells_log            = 3.0;  ///< log10(number of grid cells)
    double block_size               = 3.0;  ///< number of equations per cell (numEq)
    double well_density             = 0.0;  ///< num_wells / num_cells (coupling intensity)
    double nl_residual_trend        = 1.0;  ///< prev_norm / prev2_norm (>1=diverging)
    // Medium-impact features
    double num_phases               = 3.0;  ///< active phases: 1, 2, or 3
    double dt_cut_count             = 0.0;  ///< consecutive timestep cuts (resets on success)
    double prev2_linsolver_iters    = 0.0;  ///< Krylov iterations two solves ago (trend signal)
    double condition_number_estimate= 1.0;  ///< max_diag / min_diag over sampled rows
    double bhp_well_fraction        = 0.0;  ///< fraction of wells currently on BHP control
    // Newton convergence measures (AbstractISTLSolver::setNewtonConvergence):
    // flow's own convergence values of the state about to be solved for, each
    // divided by its strict tolerance, so dimensionless and independent of the
    // partitioning.
    double cnv_ratio                = 1.0;  ///< max over equations of CNV / tolerance
    double mb_ratio                 = 1.0;  ///< max over equations of mass balance / tolerance
    double cnv0_ratio               = 1.0;  ///< cnv_ratio at Newton iteration 0 of this attempt
    double cnv_contraction          = 1.0;  ///< cnv_ratio / its value at the previous Newton iteration (1.0 at iteration 0)
    /// L2 norm of the right-hand side over the owned rows of all ranks only.
    double nl_residual_norm_owned   = 1.0;
    /// Number of cells, counting each once (owned rows of all ranks).
    /// num_cells_log counts overlap cells on every rank that holds them.
    double num_cells_owned          = 1.0;

    static constexpr int kNumFeatures = 28;

    /// Return all features normalised to approximately [0, 1].
    std::array<float, kNumFeatures> toArray() const
    {
        auto c01 = [](double v) -> float {
            return static_cast<float>(std::clamp(v, 0.0, 1.0));
        };
        return {{
            // original 12
            static_cast<float>(std::log1p(dt_days) / 7.0),
            c01(dt_ratio / 10.0),
            static_cast<float>((std::log10(std::max(nl_residual_norm, 1e-14)) + 14.0) / 14.0),
            c01(nl_residual_reduce),
            c01(nl_iteration / 20.0),
            static_cast<float>(std::log1p(nnz_per_row) / 5.0),
            c01(diag_dominance / 4.0),
            c01(prev_linsolver_iters / 50.0),
            static_cast<float>(std::clamp(prev_solve_failed, 0.0, 1.0)),
            c01(time_elapsed_frac),
            c01(num_cells_log / 6.0),
            c01(block_size / 6.0),
            // highest-impact new (sweep5)
            c01(well_density * 200.0),                       // 0.5% density → 1.0
            static_cast<float>(                              // log: 0.01→0, 1→0.5, 100→1
                (std::log10(std::clamp(nl_residual_trend, 0.01, 100.0)) + 2.0) / 4.0),
            // medium-impact new
            c01(num_phases / 3.0),                           // 1/2/3 → 0.33/0.67/1.0
            c01(dt_cut_count / 5.0),                         // 5 cuts → 1.0
            c01(prev2_linsolver_iters / 50.0),               // same scale as prev_linsolver_iters
            static_cast<float>(                              // log: 1→0, 1e5→0.5, 1e10→1
                std::clamp(std::log10(std::max(condition_number_estimate, 1.0)) / 10.0,
                           0.0, 1.0)),
            c01(bhp_well_fraction),                          // already [0,1]
            // 19: diag_dominance on a log scale (0.1 → 0, 1 → 0.25, 1e3 → 1), set
            // for the ratio of sums over all owned rows: log10 runs from -0.2
            // (Norne) to 2.1 (SPE11B) in the bulk and up to 6 on the first
            // tiny steps.  Models trained on the earlier first-200-rows probe
            // (slot 6, or this slot as log10(max(x,1))/10) are not valid here.
            c01((std::log10(std::max(diag_dominance, 0.1)) + 1.0) / 4.0),
            // 20: nl_residual_norm on a wider log scale (1e-14 → 0, 1e4 → 1).  Slot 2
            // is not clipped and runs to 1.0..1.22 on black-oil decks (norms 1..1e3
            // in field units); below 1e4 slot 20 is slot 2 scaled by 14/18.
            c01((std::log10(std::max(nl_residual_norm, 1e-14)) + 14.0) / 18.0),
            // 21-27: plain log10 values, not scaled to [0, 1]; models that read
            // them are trained on standardised inputs with the standardisation
            // folded into their first layer (train_cpr_amg_policy.py --standardise).
            lg(cnv_ratio),                // 21
            lg(mb_ratio),                 // 22
            lg(cnv0_ratio),               // 23
            lg(cnv_contraction),          // 24
            lg(dt_days),                  // 25
            lg(nl_residual_norm_owned),   // 26
            lg(num_cells_owned)           // 27
        }};
    }

    /// log10 of a non-negative value, kept finite: log10(max(v, 1e-30)) clamped to [-30, 30].
    static float lg(double v)
    {
        return static_cast<float>(std::clamp(std::log10(std::max(v, 1e-30)), -30.0, 30.0));
    }
};

} // namespace Opm

#endif // OPM_CPR_POLICY_FEATURES_HPP
