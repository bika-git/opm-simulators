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
#ifndef OPM_NEURAL_TIME_STEP_POLICY_HPP
#define OPM_NEURAL_TIME_STEP_POLICY_HPP

#include <opm/common/OpmLog/OpmLog.hpp>
#include <opm/ml/ml_model.hpp>
#include <opm/simulators/timestepping/ConvergenceReport.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Opm {

/// Neural time-step policy.
///
/// After a converged timestep flow's time-step controller proposes the next
/// step size.  The policy estimates, for candidate sizes up to that proposal,
/// the probability that the next attempt will be chopped, and takes the
/// candidate with the largest (attempted) size below the threshold.  It never
/// proposes more than the controller, and under the attempt frame (below) it
/// never makes the substep timer attempt a longer step than for the
/// controller's proposal.  It does not act after a chop (flow's restart factor
/// applies there).
///
/// The model (doc/neural_cpr/train_timestep_policy.py) is an MLP in the binary
/// format read by Opm::ML::NNModel whose single output is the logit of the
/// chop probability.  Its inputs are a selection ("layout") of the slots
/// below, all known after the converged step:
///   0 log10(size of the next attempt / step just taken)
///   1 Newton iterations of the step just taken / 20
///   2 linear iterations per Newton iteration of that step / 20
///   3 log10 of the largest CNV / strict tolerance over the reservoir
///     equations at Newton iteration 0 of that step
///   4 the same at its last (converged) Newton iteration
///   5 log10 of the largest mass balance / strict tolerance at iteration 0
///   6 the same at its last Newton iteration
///   7 (slot 4 - slot 3) / Newton iterations
/// The ratios (clamped to [1e-4, 1e6]) are the ones flow hands the linear
/// solver before each solve (setNewtonConvergence): global, so identical at
/// any MPI rank count.  They depend on the Newton settings: with
/// --newton-min-iterations=1 (the default) a step can converge after one
/// Newton iteration with its CNV still up to ToleranceCnvRelaxed, which is
/// what slot 4 picks up; models with slots 3..7 were trained on such runs.
/// The strict tolerances are the model's current ones (with --enable-tuning a
/// TUNING keyword can change them; training reads the start values from the
/// PRT).  A NaN ratio counts as missing (the proposal stands).
///
/// The layout follows from the model's input count: 3 = slots 0,1,2 (the
/// 2026-11-24 models), 5 = slots 0,1,2,3,4; OPM_TIMESTEP_FEATURES=i,j,...
/// sets any other layout.
///
/// Slot 0 ("evaluation frame", OPM_TIMESTEP_EVAL):
///   attempt   the size the substep timer will actually attempt for the
///             candidate (maximum time step, then the remaining time of the
///             report step: AdaptiveSimulatorTimer::provideTimeStepEstimate),
///             which is what the training labels refer to.  After the last
///             substep of a report step that size is decided by the next
///             report step, so the policy does not act there.  Candidates
///             the timer would attempt longer than the proposal are skipped.
///             Default for every layout except slots 0,1,2.
///   proposal  the candidate itself, acting after every converged substep:
///             the 2026-11-24 behaviour, default for the layout 0,1,2 (the
///             2026-11-24 models).  The chosen size is at most the proposal,
///             but the timer's remaining-time rules can then attempt a longer
///             step than for the proposal.
///
/// OPM_TIMESTEP_MODEL=path enables it; OPM_TIMESTEP_THRESHOLD (default 0.2) is
/// the largest accepted chop probability.
class NeuralTimeStepPolicy {
public:
    enum Slot : int {
        DtChange = 0,
        PrevIters,
        PrevLin,
        Cnv0,
        CnvLast,
        Mb0,
        MbLast,
        Contraction,
        kNumSlots
    };
    /// Input count of the original layout (slots 0, 1, 2).
    static constexpr int kNumFeatures = 3;
    /// Clamp of the convergence ratios before the log10 (as in training).
    static constexpr double kRatioMin = 1e-4;
    static constexpr double kRatioMax = 1e6;

    /// What slot 0 measures, see the class documentation.
    enum class Eval { Proposal, Attempt };

    /// What the policy knows about the converged step just taken.
    struct StepInputs {
        int newton_its = 0;
        int linear_its = 0;
        /// Newton convergence of that step: largest value over the reservoir
        /// equations, each over its strict tolerance.  Negative = unknown.
        double cnv0 = -1.0;      ///< CNV at Newton iteration 0
        double cnv_last = -1.0;  ///< CNV at the last Newton iteration
        double mb0 = -1.0;       ///< mass balance at Newton iteration 0
        double mb_last = -1.0;   ///< mass balance at the last Newton iteration

        bool hasConvergence() const
        {
            return cnv0 >= 0.0 && cnv_last >= 0.0 && mb0 >= 0.0 && mb_last >= 0.0;
        }
    };

    /// Strict convergence tolerances (BlackoilModelParameters).
    struct StrictTolerances {
        double cnv;             ///< ToleranceCnv
        double mb;              ///< ToleranceMb
        double cnv_energy;      ///< ToleranceCnvEnergy
        double energy_balance;  ///< ToleranceEnergyBalance
    };

    /// The outcome of decide().
    struct Decision {
        double chosen = 0.0;            ///< size to hand to the substep timer
        double probability = 0.0;       ///< chop probability of the chosen candidate
        double attempt_proposal = 0.0;  ///< size the timer attempts for the proposal
        double attempt_chosen = 0.0;    ///< size the timer attempts for the chosen candidate
        const char* note = "";          ///< why the policy did not evaluate (empty if it did)
    };

    NeuralTimeStepPolicy(const std::string& model_path, double threshold)
        : threshold_(threshold)
    {
        try {
            valid_ = model_.loadModel(model_path);
        } catch (const std::exception& e) {
            OpmLog::warning("NeuralTimeStepPolicy: failed to load model from '"
                            + model_path + "': " + e.what() + " — policy disabled");
            valid_ = false;
        }
        if (valid_)
            valid_ = setLayout(readModelInputSize(model_path)) && setEval();
    }

    /// The policy of $OPM_TIMESTEP_MODEL, or null.  Loaded once per process.
    static const NeuralTimeStepPolicy* fromEnvironment()
    {
        static const std::unique_ptr<NeuralTimeStepPolicy> policy = [] {
            std::unique_ptr<NeuralTimeStepPolicy> p;
            const char* path = std::getenv("OPM_TIMESTEP_MODEL");
            if (!path || !*path)
                return p;
            const char* thr = std::getenv("OPM_TIMESTEP_THRESHOLD");
            p = std::make_unique<NeuralTimeStepPolicy>(path, thr ? std::atof(thr) : 0.2);
            if (!p->valid_) {
                p.reset();
                return p;
            }
            std::string layout;
            for (const int s : p->layout_)
                layout += (layout.empty() ? "" : ",") + std::to_string(s);
            OpmLog::info(fmt::format("NeuralTimeStepPolicy: loaded model from {} "
                                     "(inputs: slots {}; slot 0 at the {}; largest accepted "
                                     "chop probability {})",
                                     path, layout, p->evalName(), p->threshold_));
            return p;
        }();
        return policy.get();
    }

    /// Largest CNV and mass-balance value over the reservoir equations of one
    /// convergence report, each over its strict tolerance, as
    /// NonlinearSystemBlackOilReservoir::solveJacobianSystem computes them for
    /// the linear solver.  \p is_energy(component index) selects the energy
    /// tolerances.
    template <class IsEnergy>
    static std::pair<double, double>
    convergenceRatios(const ConvergenceReport& report, const StrictTolerances& tol,
                      const IsEnergy& is_energy)
    {
        using RF = ConvergenceReport::ReservoirFailure;
        double cnv = 0.0;
        double mb = 0.0;
        for (const auto& m : report.reservoirConvergence()) {
            if (m.type() == RF::Type::Cnv) {
                cnv = std::max(cnv, m.value() / (is_energy(m.phase()) ? tol.cnv_energy : tol.cnv));
            }
            else if (m.type() == RF::Type::MassBalance) {
                mb = std::max(mb, m.value() / (is_energy(m.phase()) ? tol.energy_balance : tol.mb));
            }
        }
        return {cnv, mb};
    }

    /// Set the Newton convergence of \p in from the convergence reports of
    /// the step just taken, one per Newton iteration (front: iteration 0,
    /// back: the converged state).  Left unknown if a value is NaN (training
    /// drops such rows).
    template <class IsEnergy>
    static void setConvergence(StepInputs& in, const std::vector<ConvergenceReport>& reports,
                               const StrictTolerances& tol, const IsEnergy& is_energy)
    {
        if (reports.empty())
            return;
        const auto [cnv0, mb0] = convergenceRatios(reports.front(), tol, is_energy);
        const auto [cnv_last, mb_last] = convergenceRatios(reports.back(), tol, is_energy);
        if (std::isnan(cnv0) || std::isnan(mb0) || std::isnan(cnv_last) || std::isnan(mb_last))
            return;
        in.cnv0 = cnv0;
        in.mb0 = mb0;
        in.cnv_last = cnv_last;
        in.mb_last = mb_last;
    }

    /// Whether the layout uses the Newton convergence inputs (slots 3..7).
    bool needsConvergence() const
    {
        return std::any_of(layout_.begin(), layout_.end(), [](int s) { return s >= Cnv0; });
    }

    /// All slot values for a next attempt of size \p size after the step \p in
    /// of size \p dt_taken.
    static std::array<double, kNumSlots>
    slots(double size, double dt_taken, const StepInputs& in)
    {
        std::array<double, kNumSlots> s{};
        s[DtChange] = std::log10(size / dt_taken);
        s[PrevIters] = in.newton_its / 20.0;
        s[PrevLin] = in.linear_its / static_cast<double>(std::max(in.newton_its, 1)) / 20.0;
        s[Cnv0] = logRatio(in.cnv0);
        s[CnvLast] = logRatio(in.cnv_last);
        s[Mb0] = logRatio(in.mb0);
        s[MbLast] = logRatio(in.mb_last);
        s[Contraction] = (s[CnvLast] - s[Cnv0]) / std::max(in.newton_its, 1);
        return s;
    }

    /// Probability that a next attempt of size \p size is chopped, after the
    /// converged step \p in of size \p dt_taken.  0 (the proposal stands) if
    /// the layout needs the Newton convergence and \p in lacks it, or if the
    /// model fails.
    double chopProbability(double size, double dt_taken, const StepInputs& in) const
    {
        if (!valid_ || (needsConvergence() && !in.hasConvergence()))
            return 0.0;
        const auto s = slots(size, dt_taken, in);
        Opm::ML::Tensor<float> x(static_cast<int>(layout_.size()));
        for (std::size_t i = 0; i < layout_.size(); ++i)
            x(static_cast<int>(i)) = static_cast<float>(s[layout_[i]]);
        Opm::ML::Tensor<float> out;
        try {
            if (!model_.apply(x, out) || out.data_.empty())
                return 0.0;
        } catch (const std::exception&) {
            return 0.0;
        }
        return 1.0 / (1.0 + std::exp(-static_cast<double>(out.data_[0])));
    }

    /// The 3-input form (Newton and linear iterations only).
    double chopProbability(double size, double dt_taken, int newton_its, int linear_its) const
    {
        StepInputs in;
        in.newton_its = newton_its;
        in.linear_its = linear_its;
        return chopProbability(size, dt_taken, in);
    }

    /// The size to propose to the substep timer after the converged step
    /// \p in of size \p dt_taken.  Candidates: the controller's \p proposal,
    /// then multiples of \p dt_taken from 2 down to 0.5 that are below it.
    /// Slot 0 of a candidate c is \p attempt(c) (the size the timer will
    /// attempt for c) under Eval::Attempt, c under Eval::Proposal.  Takes the
    /// candidate with the largest such size among those whose chop
    /// probability is below the threshold, the first on ties; if none, the
    /// one with the smallest size.  Under Eval::Proposal this is exactly the
    /// 2026-11-24 rule (the largest candidate below the threshold, else the
    /// smallest).  Under Eval::Attempt only candidates with attempt(c) <=
    /// attempt(proposal) count, so the proposal stands whenever its own
    /// attempt is below the threshold, and the proposal stands when
    /// \p report_step_done (the next report step decides the attempted size).
    /// Deterministic given its inputs (global quantities), so every rank
    /// chooses the same.
    template <class AttemptSize>
    Decision decide(double dt_taken, double proposal, const StepInputs& in,
                    const AttemptSize& attempt, bool report_step_done) const
    {
        return decideAs(eval_, dt_taken, proposal, in, attempt, report_step_done);
    }

    /// Eval::Proposal form without the timer (sizes are the candidates).
    double choose(double dt_taken, double proposal, const StepInputs& in,
                  double* probability = nullptr) const
    {
        const auto d = decideAs(Eval::Proposal, dt_taken, proposal, in,
                                [](const double c) { return c; }, false);
        if (probability)
            *probability = d.probability;
        return d.chosen;
    }

    /// The 3-input form (Newton and linear iterations only).
    double choose(double dt_taken, double proposal, int newton_its, int linear_its,
                  double* probability = nullptr) const
    {
        StepInputs in;
        in.newton_its = newton_its;
        in.linear_its = linear_its;
        return choose(dt_taken, proposal, in, probability);
    }

    double threshold() const { return threshold_; }
    const std::vector<int>& layout() const { return layout_; }
    Eval eval() const { return eval_; }
    const char* evalName() const
    {
        return eval_ == Eval::Attempt ? "attempted size" : "proposal";
    }

private:
    template <class AttemptSize>
    Decision decideAs(Eval frame, double dt_taken, double proposal, const StepInputs& in,
                      const AttemptSize& attempt, bool report_step_done) const
    {
        Decision d;
        d.chosen = proposal;
        d.attempt_proposal = attempt(proposal);
        d.attempt_chosen = d.attempt_proposal;
        if (frame == Eval::Attempt && report_step_done) {
            d.note = "end of report step";
            return d;
        }
        if (needsConvergence() && !in.hasConvergence()) {
            d.note = "no convergence data";
            return d;
        }
        static constexpr std::array<double, 7> factors{2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5};
        bool found = false;
        double best_c = proposal, best_size = -std::numeric_limits<double>::infinity(), best_p = 0.0;
        double low_c = proposal, low_size = std::numeric_limits<double>::infinity(), low_p = 0.0;
        const auto consider = [&](const double c) {
            const double size = (frame == Eval::Attempt) ? attempt(c) : c;
            // The timer's remaining-time rules are not monotone: a candidate
            // below the proposal can escape the half-remaining split and be
            // attempted longer than the proposal.  Under Eval::Attempt such
            // candidates are skipped, so the policy never makes flow attempt
            // a longer step than flow would attempt on its own.
            if (frame == Eval::Attempt && size > d.attempt_proposal)
                return;
            const double p = chopProbability(size, dt_taken, in);
            if (p < threshold_ && size > best_size) {
                found = true;
                best_c = c;
                best_size = size;
                best_p = p;
            }
            if (size < low_size) {
                low_c = c;
                low_size = size;
                low_p = p;
            }
        };
        consider(proposal);
        for (const double f : factors) {
            const double candidate = f * dt_taken;
            if (candidate < proposal)
                consider(candidate);
        }
        d.chosen = found ? best_c : low_c;
        d.probability = found ? best_p : low_p;
        d.attempt_chosen = attempt(d.chosen);
        return d;
    }

    static double logRatio(double r)
    {
        return std::log10(std::isnan(r) ? kRatioMax : std::clamp(r, kRatioMin, kRatioMax));
    }

    /// Input count of the model: rows of the first dense layer of the binary
    /// format (export_binary_fallback in train_cpr_policy.py: layer count, then
    /// per layer its type (3 = dense), input and output size, ...).  0 if the
    /// file does not start with a dense layer.
    static int readModelInputSize(const std::string& path)
    {
        std::ifstream f(path, std::ios::binary);
        std::uint32_t num_layers = 0, type = 0, rows = 0;
        if (!f.read(reinterpret_cast<char*>(&num_layers), 4) || num_layers == 0)
            return 0;
        if (!f.read(reinterpret_cast<char*>(&type), 4) || type != 3)
            return 0;
        if (!f.read(reinterpret_cast<char*>(&rows), 4))
            return 0;
        return static_cast<int>(rows);
    }

    /// Layout for a model of \p num_inputs inputs: OPM_TIMESTEP_FEATURES if
    /// set, else the default for that count.  False (policy disabled) if
    /// neither fits.
    bool setLayout(int num_inputs)
    {
        layout_.clear();
        if (const char* env = std::getenv("OPM_TIMESTEP_FEATURES"); env && *env) {
            std::stringstream ss(env);
            std::string tok;
            bool ok = true;
            while (std::getline(ss, tok, ',')) {
                try {
                    const int s = std::stoi(tok);
                    ok = ok && s >= 0 && s < kNumSlots;
                    layout_.push_back(s);
                } catch (const std::exception&) {
                    ok = false;
                }
            }
            const bool has_dt = std::find(layout_.begin(), layout_.end(), DtChange) != layout_.end();
            if (!ok || !has_dt || static_cast<int>(layout_.size()) != num_inputs) {
                OpmLog::warning(fmt::format("NeuralTimeStepPolicy: OPM_TIMESTEP_FEATURES={} does not fit "
                                            "the model ({} inputs; slots 0..{}, slot 0 required) "
                                            "— policy disabled", env, num_inputs, kNumSlots - 1));
                layout_.clear();
                return false;
            }
            return true;
        }
        if (num_inputs == 3)
            layout_ = {DtChange, PrevIters, PrevLin};
        else if (num_inputs == 5)
            layout_ = {DtChange, PrevIters, PrevLin, Cnv0, CnvLast};
        else {
            OpmLog::warning(fmt::format("NeuralTimeStepPolicy: no input layout for a model with {} "
                                        "inputs (3 and 5 have defaults; set OPM_TIMESTEP_FEATURES) "
                                        "— policy disabled", num_inputs));
            return false;
        }
        return true;
    }

    /// Evaluation frame: OPM_TIMESTEP_EVAL=attempt|proposal, else proposal
    /// for the layout 0,1,2 (2026-11-24 behaviour) and attempt otherwise.
    bool setEval()
    {
        const bool legacy = layout_ == std::vector<int>{DtChange, PrevIters, PrevLin};
        eval_ = legacy ? Eval::Proposal : Eval::Attempt;
        if (const char* env = std::getenv("OPM_TIMESTEP_EVAL"); env && *env) {
            const std::string v(env);
            if (v == "attempt")
                eval_ = Eval::Attempt;
            else if (v == "proposal")
                eval_ = Eval::Proposal;
            else {
                OpmLog::warning(fmt::format("NeuralTimeStepPolicy: OPM_TIMESTEP_EVAL={} is neither "
                                            "'attempt' nor 'proposal' — policy disabled", v));
                return false;
            }
        }
        return true;
    }

    mutable Opm::ML::NNModel<float> model_;
    std::vector<int> layout_;
    bool valid_ = false;
    double threshold_;
    Eval eval_ = Eval::Proposal;
};

} // namespace Opm

#endif // OPM_NEURAL_TIME_STEP_POLICY_HPP
