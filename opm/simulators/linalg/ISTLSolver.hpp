/*
  Copyright 2016 IRIS AS
  Copyright 2019, 2020 Equinor ASA
  Copyright 2020 SINTEF Digital, Mathematics and Cybernetics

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

#ifndef OPM_ISTLSOLVER_HEADER_INCLUDED
#define OPM_ISTLSOLVER_HEADER_INCLUDED

#include <dune/istl/owneroverlapcopy.hh>
#include <dune/istl/solver.hh>

#include <opm/common/CriticalError.hpp>
#include <opm/common/ErrorMacros.hpp>
#include <opm/common/Exceptions.hpp>
#include <opm/common/TimingMacros.hpp>

#include <opm/grid/utility/ElementChunks.hpp>

#include <opm/models/discretization/common/fvbaseproperties.hh>
#include <opm/models/common/multiphasebaseproperties.hh>
#include <opm/models/utils/parametersystem.hpp>
#include <opm/models/utils/propertysystem.hh>
#include <opm/simulators/flow/BlackoilModelParameters.hpp>
#include <opm/simulators/flow/FlowBaseVanguard.hpp>
#include <opm/simulators/flow/FlowBaseProblemProperties.hpp>
#include <opm/simulators/linalg/ExtractParallelGridInformationToISTL.hpp>
#include <opm/simulators/linalg/FlowLinearSolverParameters.hpp>
#include <opm/simulators/linalg/matrixblock.hh>
#include <opm/simulators/linalg/istlsparsematrixadapter.hh>
#include <opm/simulators/linalg/PreconditionerWithUpdate.hpp>
#include <opm/simulators/linalg/WellOperators.hpp>
#include <opm/simulators/linalg/WriteSystemMatrixHelper.hpp>
#include <opm/simulators/linalg/findOverlapRowsAndColumns.hpp>
#include <opm/simulators/linalg/getQuasiImpesWeights.hpp>
#include <opm/simulators/linalg/setupPropertyTree.hpp>
#include <opm/simulators/linalg/AbstractISTLSolver.hpp>
#include <opm/simulators/linalg/printlinearsolverparameter.hpp>
#include <opm/simulators/linalg/CprPolicyAction.hpp>
#include <opm/input/eclipse/EclipseState/EclipseState.hpp>
#include <opm/input/eclipse/EclipseState/Phase.hpp>
#include <opm/input/eclipse/EclipseState/Runspec.hpp>
#include <opm/input/eclipse/Schedule/Schedule.hpp>
#include <opm/input/eclipse/Schedule/Well/Well.hpp>
#include <opm/simulators/linalg/CprPolicyFeatures.hpp>
#include <opm/simulators/linalg/LinearSolveMonitor.hpp>
#include <opm/simulators/linalg/NeuralAbortPolicy.hpp>
#include <opm/simulators/linalg/NeuralLinearAbortPolicy.hpp>
#include <opm/simulators/linalg/NeuralCprPolicy.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <any>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace Opm::Properties {

namespace TTag {
struct FlowIstlSolver {
    using InheritsFrom = std::tuple<FlowIstlSolverParams>;
};
}

template <class TypeTag, class MyTypeTag>
struct WellModel;

//! Set the type of a global jacobian matrix for linear solvers that are based on
//! dune-istl.
template<class TypeTag>
struct SparseMatrixAdapter<TypeTag, TTag::FlowIstlSolver>
{
private:
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    enum { numEq = getPropValue<TypeTag, Properties::NumEq>() };
    using Block = MatrixBlock<Scalar, numEq, numEq>;

public:
    using type = typename Linear::IstlSparseMatrixAdapter<Block>;
};

} // namespace Opm::Properties

namespace Opm
{


namespace detail
{

template<class Matrix, class Vector, class Comm>
struct FlexibleSolverInfo
{
    using AbstractSolverType = Dune::InverseOperator<Vector, Vector>;
    using AbstractOperatorType = Dune::AssembledLinearOperator<Matrix, Vector, Vector>;
    using AbstractPreconditionerType = Dune::PreconditionerWithUpdate<Vector, Vector>;

    void create(const Matrix& matrix,
                bool parallel,
                const PropertyTree& prm,
                std::size_t pressureIndex,
                std::function<Vector()> weightCalculator,
                const bool forceSerial,
                Comm* comm);

    std::unique_ptr<AbstractSolverType> solver_;
    std::unique_ptr<AbstractOperatorType> op_;
    std::unique_ptr<LinearOperatorExtra<Vector,Vector>> wellOperator_;
    AbstractPreconditionerType* pre_ = nullptr;
    std::size_t interiorCellNum_ = 0;
};


#ifdef HAVE_MPI
/// Copy values in parallel.
void copyParValues(std::any& parallelInformation, std::size_t size,
                   Dune::OwnerOverlapCopyCommunication<int,int>& comm);
#endif

/// Zero out off-diagonal blocks on rows corresponding to overlap cells
/// Diagonal blocks on ovelap rows are set to diag(1.0).
template<class Matrix>
void makeOverlapRowsInvalid(Matrix& matrix,
                            const std::vector<int>& overlapRows);

/// Create sparsity pattern for block-Jacobi matrix based on partitioning of grid.
/// Do not initialize the values, that is done in copyMatToBlockJac()
template<class Matrix, class Grid>
std::unique_ptr<Matrix> blockJacobiAdjacency(const Grid& grid,
                                             const std::vector<int>& cell_part,
                                             std::size_t nonzeroes,
                                             const std::vector<std::set<int>>& wellConnectionsGraph);
}

    /// This class solves the fully implicit black-oil system by
    /// solving the reduced system (after eliminating well variables)
    /// as a block-structured matrix (one block for all cell variables) for a fixed
    /// number of cell variables np .
    template <class TypeTag>
    class ISTLSolver : public AbstractISTLSolver<GetPropType<TypeTag, Properties::SparseMatrixAdapter>,
                                                 GetPropType<TypeTag, Properties::GlobalEqVector>>
    {
    protected:
        using GridView = GetPropType<TypeTag, Properties::GridView>;
        using Scalar = GetPropType<TypeTag, Properties::Scalar>;
        using SparseMatrixAdapter = GetPropType<TypeTag, Properties::SparseMatrixAdapter>;
        using Vector = GetPropType<TypeTag, Properties::GlobalEqVector>;
        using Indices = GetPropType<TypeTag, Properties::Indices>;
        using WellModel = GetPropType<TypeTag, Properties::WellModel>;
        using Simulator = GetPropType<TypeTag, Properties::Simulator>;
        using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
        using Matrix = typename SparseMatrixAdapter::IstlMatrix;
        using ThreadManager = GetPropType<TypeTag, Properties::ThreadManager>;
        using ElementContext = GetPropType<TypeTag, Properties::ElementContext>;
        using AbstractSolverType = Dune::InverseOperator<Vector, Vector>;
        using AbstractOperatorType = Dune::AssembledLinearOperator<Matrix, Vector, Vector>;
        using AbstractPreconditionerType = Dune::PreconditionerWithUpdate<Vector, Vector>;
        using WellModelOperator = WellModelAsLinearOperator<WellModel, Vector, Vector>;
        using ElementMapper = GetPropType<TypeTag, Properties::ElementMapper>;
        using ElementChunksType = ElementChunks<GridView, Dune::Partitions::All>;

        constexpr static std::size_t pressureIndex = GetPropType<TypeTag, Properties::Indices>::pressureSwitchIdx;

        static constexpr bool enablePolymerMolarWeight = getPropValue<TypeTag, Properties::EnablePolymerMW>();
        constexpr static bool isIncompatibleWithCprw = enablePolymerMolarWeight;

#if HAVE_MPI
        using CommunicationType = Dune::OwnerOverlapCopyCommunication<int,int>;
#else
        using CommunicationType = Dune::Communication<int>;
#endif

    public:
        using AssembledLinearOperatorType = Dune::AssembledLinearOperator< Matrix, Vector, Vector >;

        static void registerParameters()
        {
            FlowLinearSolverParameters::registerParameters();
        }

        /// Construct a system solver.
        /// \param[in] simulator   The opm-models simulator object
        /// \param[in] parameters  Explicit parameters for solver setup, do not
        ///                        read them from command line parameters.
        /// \param[in] forceSerial If true, will set up a serial linear solver only,
        ///                        local to the current rank, instead of creating a
        ///                        parallel (MPI distributed) linear solver.
        ISTLSolver(const Simulator& simulator,
                   const FlowLinearSolverParameters& parameters,
                   bool forceSerial = false)
            : simulator_(simulator),
              iterations_( 0 ),
              matrix_(nullptr),
              parameters_{parameters},
              forceSerial_(forceSerial)
        {
            initialize();
        }

        /// Construct a system solver.
        /// \param[in] simulator   The opm-models simulator object
        explicit ISTLSolver(const Simulator& simulator)
            : simulator_(simulator),
              iterations_( 0 ),
              solveCount_(0),
              matrix_(nullptr)
        {
            parameters_.resize(1);
            parameters_[0].init(simulator_.vanguard().eclState().getSimulationConfig().useCPR());
            initialize();
        }

        void initialize()
        {
            OPM_TIMEBLOCK(IstlSolver);

            if (isIncompatibleWithCprw) {
                // Polymer injectivity is incompatible with the CPRW linear solver.
                // Instead of aborting the run, emit a warning and fall back to ILU0
                // so that polymer injectivity cases work with default parameters.
                if (parameters_[0].linsolver_ == "cprw" || parameters_[0].linsolver_ == "hybrid") {
                    const bool on_io_rank = (simulator_.gridView().comm().rank() == 0);
                    const std::string msg =
                        fmt::format("The polymer injectivity model is incompatible with the '{}' "
                                    "linear solver. Falling back to --linear-solver=ilu0.",
                                    parameters_[0].linsolver_);
                    if (on_io_rank) {
                        OpmLog::warning(msg);
                    }
                    parameters_[0].linsolver_ = "ilu0";
                }
            }

            if (parameters_[0].linsolver_ == "hybrid") {
                // Experimental hybrid configuration.
                // When chosen, will set up two solvers, one with CPRW
                // and the other with ILU0 preconditioner. More general
                // options may be added later.
                prm_.clear();
                parameters_.clear();
                {
                    FlowLinearSolverParameters para;
                    para.init(false);
                    para.linsolver_ = "cprw";
                    parameters_.push_back(para);
                    prm_.push_back(setupPropertyTree(parameters_[0],
                                                     Parameters::IsSet<Parameters::LinearSolverMaxIter>(),
                                                     Parameters::IsSet<Parameters::LinearSolverReduction>()));
                }
                {
                    FlowLinearSolverParameters para;
                    para.init(false);
                    para.linsolver_ = "ilu0";
                    parameters_.push_back(para);
                    prm_.push_back(setupPropertyTree(parameters_[1],
                                                     Parameters::IsSet<Parameters::LinearSolverMaxIter>(),
                                                     Parameters::IsSet<Parameters::LinearSolverReduction>()));
                }
                // ------------
            } else {
                assert(parameters_.size() == 1);
                assert(prm_.empty());

                // Do a normal linear solver setup.
                if (parameters_[0].is_nldd_local_solver_) {
                    prm_.push_back(setupPropertyTree(parameters_[0],
                                                     Parameters::IsSet<Parameters::NlddLocalLinearSolverMaxIter>(),
                                                     Parameters::IsSet<Parameters::NlddLocalLinearSolverReduction>()));
                }
                else {
                    prm_.push_back(setupPropertyTree(parameters_[0],
                                                     Parameters::IsSet<Parameters::LinearSolverMaxIter>(),
                                                     Parameters::IsSet<Parameters::LinearSolverReduction>()));
                }
            }
            flexibleSolver_.resize(prm_.size());

            const bool on_io_rank = (simulator_.gridView().comm().rank() == 0);
#if HAVE_MPI
            comm_.reset( new CommunicationType( simulator_.vanguard().grid().comm() ) );
#endif
            extractParallelGridInformationToISTL(simulator_.vanguard().grid(), parallelInformation_);

            // For some reason simulator_.model().elementMapper() is not initialized at this stage
            //const auto& elemMapper = simulator_.model().elementMapper(); //does not work.
            // Set it up manually
            ElementMapper elemMapper(simulator_.vanguard().gridView(), Dune::mcmgElementLayout());
            detail::findOverlapAndInterior(simulator_.vanguard().grid(), elemMapper, overlapRows_, interiorRows_);
            useWellConn_ = Parameters::Get<Parameters::MatrixAddWellContributions>();
            const bool ownersFirst = Parameters::Get<Parameters::OwnerCellsFirst>();
            if (!ownersFirst) {
                const std::string msg = "The linear solver no longer supports --owner-cells-first=false.";
                if (on_io_rank) {
                    OpmLog::error(msg);
                }
                OPM_THROW_NOLOG(std::runtime_error, msg);
            }

            const int interiorCellNum_ = detail::numMatrixRowsToUseInSolver(simulator_.vanguard().grid(), true);
            for (auto& f : flexibleSolver_) {
                f.interiorCellNum_ = interiorCellNum_;
            }

#if HAVE_MPI
            if (isParallel()) {
                const std::size_t size = simulator_.vanguard().grid().leafGridView().size(0);
                detail::copyParValues(parallelInformation_, size, *comm_);
            }
#endif

            // Print parameters to PRT/DBG logs.
            detail::printLinearSolverParameters(parameters_, activeSolverNum_, prm_,  simulator_.gridView().comm());

            element_chunks_ = std::make_unique<ElementChunksType>(simulator_.vanguard().gridView(), Dune::Partitions::all, ThreadManager::maxThreads());

            initNeuralPolicy();
            initAbortPolicy();
            initRetryPolicy();
            initLinearAbortPolicy();
        }

        // Drop the cached matrix pointer so initPrepare() sees the next matrix
        // as a new object.  Callers that rebuild the linear system mid-run rely
        // on this - opm-flowgeomechanics does it from FlowProblemMech when
        // fracture connections change.
        void eraseMatrix() override
        {
            matrix_ = nullptr;
            rhs_ = nullptr;
            iterations_ = 0;
            solveCount_ = 0;

            for (auto& solverInfo : flexibleSolver_) {
                solverInfo.pre_ = nullptr;
                solverInfo.solver_.reset();
                solverInfo.op_.reset();
            }
        }

        /// Load the neural CPR policy from $OPM_NEURAL_CPR_WEIGHTS (if set).
        /// Also opens the sweep log file if OPM_CPR_SWEEP_LOG is set.
        void initNeuralPolicy()
        {
            // Explicit baseline mode: retain the upstream property tree and
            // bypass both trained predictions and the rule-based fallback.
            const char* disabled = std::getenv("OPM_NEURAL_CPR_DISABLE");
            if (disabled && std::string(disabled) == "1") {
                neural_policy_.reset();
                if (simulator_.gridView().comm().rank() == 0)
                    OpmLog::info("NeuralCprPolicy: disabled (upstream solver defaults)");
                return;
            }
            const char* path = std::getenv("OPM_NEURAL_CPR_WEIGHTS");
            neural_policy_ = std::make_unique<NeuralCprPolicy>(path ? path : "");
            const bool rank0 = (simulator_.gridView().comm().rank() == 0);

            // Minimum softmax probability required before switching configs.
            // Below threshold the current config is reused, avoiding rebuilds
            // triggered by low-confidence predictions.  Default 0.6.
            const char* thr_env = std::getenv("OPM_NEURAL_CPR_CONFIDENCE");
            confidence_threshold_ = thr_env ? std::stof(thr_env) : 0.6f;

            // OPM_NEURAL_CPR_FORBID_LABELS=a,b,c — comma-separated list of
            // label indices (0-23) to exclude from selection.  The policy picks
            // the next highest-scoring allowed label instead.
            // Example: "16,17,18,19,20,21,22,23" blocks all trueimpesanalytic
            // configs for decks where that weight type is unsupported.
            {
                const char* forbid_env = std::getenv("OPM_NEURAL_CPR_FORBID_LABELS");
                if (forbid_env) {
                    std::string s(forbid_env);
                    std::string token;
                    std::vector<int> forbidden;
                    for (char c : s + ",") {
                        if (c == ',') {
                            if (!token.empty()) {
                                try { forbidden.push_back(std::stoi(token)); }
                                catch (...) {}
                                token.clear();
                            }
                        } else {
                            token += c;
                        }
                    }
                    for (int lbl : forbidden)
                        neural_policy_->forbidLabel(lbl);
                    if (rank0 && !forbidden.empty()) {
                        std::string msg = "NeuralCprPolicy: forbidden labels:";
                        for (int lbl : forbidden) msg += " " + std::to_string(lbl);
                        msg += " — will select next best allowed label";
                        OpmLog::info(msg);
                    }
                }
            }

            // Guards: rule out configs that cannot work or are redundant on this
            // deck, and set the anchor (the flow-default solver):
            //   no oil phase  -> trueimpesanalytic (labels 16-23) aborts
            //   wells present -> only cprw (cpr ignores the well coupling)
            //   no wells      -> cprw == cpr, so use the cpr labels (anchor 8)
            // OPM_NEURAL_CPR_GUARDS=0 disables the guards.
            const bool has_wells = simulator_.vanguard().schedule().numWells() > 0;
            anchor_label_ = has_wells ? 12 : 8;
            {
                const char* guards_env = std::getenv("OPM_NEURAL_CPR_GUARDS");
                if (!(guards_env && std::string(guards_env) == "0")) {
                    // From the deck: the fluid system is not initialised yet
                    // when the linear solver is constructed.
                    const bool has_oil = simulator_.vanguard().eclState()
                        .runspec().phases().active(Phase::OIL);
                    for (int lbl = 0; lbl < 24; ++lbl) {
                        const bool cprw = (lbl / 4) % 2 == 1;
                        if ((!has_oil && lbl >= 16) || cprw != has_wells)
                            neural_policy_->forbidLabel(lbl);
                    }
                    if (rank0)
                        OpmLog::info(std::string("NeuralCprPolicy: guards for a deck ")
                                     + (has_wells ? "with" : "without") + " wells and "
                                     + (has_oil ? "with" : "without") + " oil; anchor label "
                                     + std::to_string(anchor_label_));
                }
            }

            // OPM_NEURAL_CPR_MIN_GAIN=g selects anchored decisions for cost
            // models (train_cpr_cost.py, exported with tau=1): stay on the anchor
            // unless another config is predicted cheaper by more than g in
            // log-cost (0.05 ≈ 5 %).
            if (const char* gain_env = std::getenv("OPM_NEURAL_CPR_MIN_GAIN")) {
                anchored_mode_ = true;
                min_gain_ = std::stof(gain_env);
                if (rank0)
                    OpmLog::info("NeuralCprPolicy: anchored cost-model decisions, min gain "
                                 + std::to_string(min_gain_));
            }

            // OPM_NEURAL_CPR_ACTIONS=amg: the model (train_cpr_amg_policy.py)
            // chooses the pressure AMG's prolongation damping and coarsening
            // target at each setup rebuild, anchored on the defaults; the CPR
            // variant itself stays as configured.
            if (const char* actions = std::getenv("OPM_NEURAL_CPR_ACTIONS");
                actions && std::string(actions) == "amg") {
                amg_mode_ = true;
                if (rank0)
                    OpmLog::info("NeuralCprPolicy: choosing AMG prolongation damping and "
                                 "coarsening target, min gain " + std::to_string(min_gain_));
            }

            // OPM_NEURAL_CPR_DEFAULTS_AFTER_FAILURE=0: behave as the committed
            // version 4d2e7cb4c, where a linear solve that fails by throwing
            // (the usual failure: the iteration cap is reached) left the
            // failed-solve flag unchanged, so the models also decided at the
            // first setup after it.  Default (unset or 1): the flag is set and
            // that setup uses the defaults.  A give-up of the abort policy sets
            // the flag either way, as in 4d2e7cb4c.
            if (const char* e = std::getenv("OPM_NEURAL_CPR_DEFAULTS_AFTER_FAILURE");
                e && std::string(e) == "0") {
                defaults_after_failure_ = false;
                if (rank0)
                    OpmLog::info("NeuralCprPolicy: no fallback to the defaults after a "
                                 "failed linear solve (as in 4d2e7cb4c)");
            }

            // OPM_NEURAL_CPR_AMG_AFTER_FAILURE=1: the AMG model keeps the default
            // damping and coarsening target until the run's first linear-solver
            // failure, then decides at every setup for the rest of the run.
            // Give-ups of the abort policy do not count.  Off by default.
            if (const char* e = std::getenv("OPM_NEURAL_CPR_AMG_AFTER_FAILURE");
                e && std::string(e) == "1") {
                amg_after_failure_ = true;
                if (rank0)
                    OpmLog::info("NeuralCprPolicy: the AMG model keeps the defaults until "
                                 "the first linear-solver failure");
            }

            // OPM_NEURAL_CPR_AMG_WEIGHTS=file: a second, AMG-parameter model
            // that runs together with the variant model of OPM_NEURAL_CPR_WEIGHTS.
            // At each setup rebuild the variant model picks the CPR variant,
            // then this model picks the pressure AMG's damping and coarsening
            // target for it, anchored on the defaults with
            // OPM_NEURAL_CPR_AMG_MIN_GAIN (default 0.05).  Ignored with
            // OPM_NEURAL_CPR_ACTIONS=amg, where the main model is the AMG model.
            if (const char* amg_path = std::getenv("OPM_NEURAL_CPR_AMG_WEIGHTS");
                amg_path && *amg_path && !amg_mode_) {
                amg_policy_ = std::make_unique<NeuralCprPolicy>(amg_path);
                if (const char* g = std::getenv("OPM_NEURAL_CPR_AMG_MIN_GAIN"))
                    amg_min_gain_ = std::stof(g);
                if (!amg_policy_->isLoaded()) {
                    amg_policy_.reset();
                    if (rank0)
                        OpmLog::warning("NeuralCprPolicy: could not load AMG model "
                                        + std::string(amg_path) + "; AMG parameters stay at their defaults");
                } else if (rank0) {
                    OpmLog::info("NeuralCprPolicy: AMG model " + std::string(amg_path)
                                 + " chooses damping and coarsening target after the variant, min gain "
                                 + std::to_string(amg_min_gain_));
                }
            }

            if (rank0) {
                if (neural_policy_->isLoaded())
                    OpmLog::info("NeuralCprPolicy: loaded model from "
                                 + std::string(path)
                                 + " (confidence threshold "
                                 + std::to_string(confidence_threshold_) + ")");
                else
                    OpmLog::info("NeuralCprPolicy: active (rule-based fallback)");
            }

            const char* log_path = std::getenv("OPM_CPR_SWEEP_LOG");
            // Sweep mode must be decided identically on every rank: prepare()
            // branches on it, and both branches contain collectives
            // (extractFeatures / applyNeuralPolicy).  Only rank 0 owns the file.
            sweep_mode_ = (log_path != nullptr);
            if (log_path && rank0) {
                sweep_log_ = std::make_unique<std::ofstream>(
                    log_path, std::ios::app);
                if (sweep_log_->is_open() && sweep_log_->tellp() == 0) {
                    *sweep_log_
                        << "config,episode,newton_iter,total_ms,"
                           "dt_days,dt_ratio,nl_residual_norm,nl_residual_reduce,"
                           "nl_iteration,nnz_per_row,diag_dominance,"
                           "prev_linsolver_iters,prev_solve_failed,"
                           "time_elapsed_frac,num_cells_log,block_size,"
                           "setup_rebuilt,setup_ms,solve_ms,"
                           // Slots 12-18 of toArray(), so a model trained on
                           // these CSVs has seen every input it reads at run
                           // time.  After solve_ms, so the columns before keep
                           // their positions.
                           "well_density,nl_residual_trend,"
                           "num_phases,dt_cut_count,prev2_linsolver_iters,"
                           "condition_number_estimate,bhp_well_fraction,"
                           // Newton convergence measures and the owned-row
                           // norm (slots 21-24, 26 of toArray()).
                           "cnv_ratio,mb_ratio,cnv0_ratio,cnv_contraction,"
                           "nl_residual_norm_owned,num_cells_owned\n";
                }
                OpmLog::info("NeuralCprPolicy: sweep logging to "
                             + std::string(log_path));
            }
        }

        /// OPM_CPR_ABORT_MODEL=path enables the neural early-abort policy, and
        /// OPM_CPR_ABORT_THRESHOLD (default 0.95) is the probability of the
        /// attempt being chopped above which the solve's iteration budget is set
        /// to zero.  Independent of the config policy; off in sweep mode, which
        /// records unperturbed runs.  An optional <model>.meta file selects the
        /// residual inputs (2-norm or Flow's CNV) and the input layout, see
        /// NeuralAbortPolicy; the log line at load time says which are in use.
        /// OPM_CPR_ABORT_AFTER_FAILURE=1 makes the policy wait for the run's
        /// first linear-solver failure before it may give up (off by default).
        void initAbortPolicy()
        {
            const char* path = std::getenv("OPM_CPR_ABORT_MODEL");
            if (!path || sweep_mode_)
                return;
            const char* thr = std::getenv("OPM_CPR_ABORT_THRESHOLD");
            abort_policy_ = std::make_unique<NeuralAbortPolicy>(path, thr ? std::stod(thr) : 0.95);
            int loaded = abort_policy_->isLoaded() ? 1 : 0;
            if (isParallel()) {
                // Every rank reads the model and its .meta file, and decideAbort()
                // (and abortFeatures() with the 2-norm residual) contain
                // collectives: the ranks must agree on whether the policy is on
                // and on its residual source.
                const auto& comm = simulator_.gridView().comm();
                const int cnv = (abort_policy_->residual() == NeuralAbortPolicy::Residual::Cnv) ? 1 : 0;
                if (comm.min(loaded) == 0) {
                    loaded = 0;
                } else if (comm.min(cnv) != comm.max(cnv)) {
                    loaded = 0;
                    if (comm.rank() == 0)
                        OpmLog::warning("NeuralAbortPolicy: the ranks read different residual "
                                        "sources from " + std::string(path) + ".meta — aborts disabled");
                }
            }
            if (!loaded) {
                abort_policy_.reset();
                return;
            }
            if (simulator_.gridView().comm().rank() == 0)
                OpmLog::info("NeuralAbortPolicy: loaded model from " + std::string(path)
                             + " (abort above probability "
                             + std::to_string(abort_policy_->threshold()) + "); "
                             + abort_policy_->describeInputs());

            // OPM_CPR_ABORT_AFTER_FAILURE=1: no give-up until the run's first
            // linear-solver failure, then the policy decides at every solve for
            // the rest of the run.  Its own give-ups do not count as failures.
            // While it waits, the attempt history is still updated, so its
            // inputs are complete when it starts.  Off by default.
            if (const char* e = std::getenv("OPM_CPR_ABORT_AFTER_FAILURE");
                e && std::string(e) == "1") {
                abort_after_failure_ = true;
                if (simulator_.gridView().comm().rank() == 0)
                    OpmLog::info("NeuralAbortPolicy: no give-up until the first "
                                 "linear-solver failure");
            }
        }

        /// OPM_CPR_RETRY_MAXITER=N (N > 0) enables the failed-solve retry.  A
        /// linear solve that misses the relaxed tolerance is normally reported
        /// as a failure at once, and flow chops the time step.  With the retry,
        /// the preconditioner is first rebuilt on the current matrix and the
        /// solve repeated from the same start with at most N iterations; only if
        /// that also misses the relaxed tolerance is the failure reported.  Off
        /// in sweep mode, which records unperturbed runs.
        void initRetryPolicy()
        {
            const char* n = std::getenv("OPM_CPR_RETRY_MAXITER");
            if (!n || !*n || sweep_mode_)
                return;
            retry_maxiter_ = std::max(0, std::atoi(n));
            if (retry_maxiter_ > 0 && simulator_.gridView().comm().rank() == 0)
                OpmLog::info("Linear solver: a failed solve is retried once with a rebuilt "
                             "preconditioner and at most " + std::to_string(retry_maxiter_)
                             + " iterations (OPM_CPR_RETRY_MAXITER)");
        }

        /// OPM_CPR_LINABORT_MODEL=path enables the neural abort inside the linear
        /// solve (NeuralLinearAbortPolicy).  After each convergence check of the
        /// Krylov solver the model estimates, from the residual history of the
        /// solve so far, the probability that the solve ends as a failure; above
        /// OPM_CPR_LINABORT_THRESHOLD (default 0.99) the solve is ended and
        /// reported as the failure it would have been at the iteration cap, so
        /// Flow cuts the time step as it does today.  OPM_CPR_LINABORT_MIN_CHECK
        /// (default 2) is the first check at which the model may act (BiCGSTAB
        /// checks twice per iteration).  OPM_CPR_LINABORT_LOG=path writes the
        /// residual history of every solve (rank 0), with or without a model.
        /// Off by default and in sweep mode, which records unperturbed runs.
        void initLinearAbortPolicy()
        {
            const char* path = std::getenv("OPM_CPR_LINABORT_MODEL");
            const char* log = std::getenv("OPM_CPR_LINABORT_LOG");
            const bool want_model = path && *path;
            const bool want_log = log && *log;
            if (sweep_mode_ || (!want_model && !want_log))
                return;
            const auto& comm = simulator_.gridView().comm();
            if (want_model) {
                const char* thr = std::getenv("OPM_CPR_LINABORT_THRESHOLD");
                const char* mc = std::getenv("OPM_CPR_LINABORT_MIN_CHECK");
                linabort_policy_ = std::make_unique<NeuralLinearAbortPolicy>(
                    path, (thr && *thr) ? std::stod(thr) : 0.99, (mc && *mc) ? std::atoi(mc) : 2);
                // stop() runs on every rank on the same (global) residual
                // norms: the ranks must agree on whether the model is there.
                int loaded = linabort_policy_->isLoaded() ? 1 : 0;
                if (isParallel())
                    loaded = comm.min(loaded);
                if (!loaded)
                    linabort_policy_.reset();
                else if (comm.rank() == 0)
                    OpmLog::info("NeuralLinearAbortPolicy: loaded model from " + std::string(path)
                                 + " (a linear solve is ended above failure probability "
                                 + std::to_string(linabort_policy_->threshold()) + ", from check "
                                 + std::to_string(linabort_policy_->minCheck()) + "); "
                                 + linabort_policy_->describeInputs());
            }
            if (want_log && comm.rank() == 0) {
                linabort_log_ = std::make_unique<std::ofstream>(log);
                *linabort_log_ << "# day dt_days newton_iter iterations converged failed stopped "
                                  "reduction probability | residual norm at every convergence check\n";
                linabort_log_->precision(8);
            }
            linabort_monitor_ = linabort_policy_ || want_log;
        }

        /// Start recording the residual norms of the solve that follows, and
        /// let the policy, if there is one, end it.  \p prob receives the
        /// failure probability of the policy's last decision.
        void armLinearSolveMonitor(double& prob)
        {
            auto& mon = detail::linearSolveMonitor();
            mon.norms.clear();
            mon.stopped = false;
            mon.stop = nullptr;
            linabort_stopped_ = false;
            if (linabort_policy_) {
                // BiCGSTAB checks the residual after each half iteration.
                const int max_checks = 2 * prm_[activeSolverNum_].template get<int>("maxiter", 200);
                const double relaxed = parameters_[activeSolverNum_].relaxed_linear_solver_reduction_;
                const int newton_iter = simulator_.problem().iterationContext().iteration();
                mon.stop = [this, max_checks, relaxed, newton_iter, &prob](const std::vector<double>& norms) {
                    // The start residual of the attempt's first solve: the
                    // reference for the Newton trend input.
                    if (norms.size() == 1 && (newton_iter == 0 || !(linabort_attempt_r0_ > 0.0)))
                        linabort_attempt_r0_ = norms[0];
                    return linabort_policy_->stop(norms, max_checks, relaxed, newton_iter,
                                                  linabort_attempt_r0_, prob);
                };
            }
            mon.active = true;
        }

        /// The solve has returned.  A solve the policy ended comes back as
        /// converged (the scalar product reported a zero norm to end the Krylov
        /// iteration): turn it into the failure it was predicted to be, with its
        /// true reduction, which the policy keeps at or above the relaxed
        /// tolerance, so that checkConvergence() throws as for a failure at the cap.
        void finishLinearSolveMonitor(Dune::InverseOperatorResult& result, const double prob)
        {
            auto& mon = detail::linearSolveMonitor();
            mon.active = false;
            mon.stop = nullptr;
            const std::size_t n = mon.norms.size();
            if (mon.stopped && n >= 2 && mon.norms[0] > 0.0) {
                linabort_stopped_ = true;
                result.converged = false;
                result.reduction = mon.norms[n - 1] / mon.norms[0];
                ++linabort_stops_;
                if (simulator_.gridView().comm().rank() == 0)
                    OpmLog::debug(fmt::format("NeuralLinearAbortPolicy: linear solve ended after {:.1f} of {} "
                                              "iterations (reduction {:.3g}, failure probability {:.4f}); "
                                              "{} solves ended so far",
                                              0.5 * (n - 1), prm_[activeSolverNum_].template get<int>("maxiter", 200),
                                              result.reduction, prob, linabort_stops_));
            }
            if (linabort_log_) {
                const double relaxed = parameters_[activeSolverNum_].relaxed_linear_solver_reduction_;
                const bool failed = !result.converged && !(result.reduction < relaxed);
                *linabort_log_ << simulator_.time() / 86400.0 << ' '
                               << simulator_.timeStepSize() / 86400.0 << ' '
                               << simulator_.problem().iterationContext().iteration() << ' '
                               << result.iterations << ' '
                               << (result.converged ? 1 : 0) << ' '
                               << (failed ? 1 : 0) << ' '
                               << (linabort_stopped_ ? 1 : 0) << ' '
                               << result.reduction << ' ' << prob << " |";
                for (const double v : mon.norms)
                    *linabort_log_ << ' ' << v;
                *linabort_log_ << '\n';
            }
        }

        /// Rebuild the preconditioner on the current matrix and repeat a failed
        /// solve from its start (\p x0, \p b0), with at most retry_maxiter_
        /// iterations.  \p result becomes the retry's result, with the
        /// iterations of both solves.  The solver built here is replaced at the
        /// next prepare(), so later solves use the normal settings.  All ranks
        /// take the same branch, since the convergence result is global.
        void retrySolve(Vector& x, const Vector& x0, const Vector& b0,
                        Dune::InverseOperatorResult& result)
        {
            OPM_TIMEBLOCK(flexibleSolverRetry);
            const int first_its = result.iterations;
            const double first_reduction = result.reduction;
            auto& prm = prm_[activeSolverNum_];
            const int maxiter = prm.get("maxiter", 20);
            prm.put("maxiter", std::max(maxiter, retry_maxiter_));
            force_recreate_ = true;
            prepareFlexibleSolver();
            x = x0;
            *rhs_ = b0;
            Dune::InverseOperatorResult retry;
            flexibleSolver_[activeSolverNum_].solver_->apply(x, *rhs_, retry);
            prm.put("maxiter", maxiter);
            force_recreate_ = true;   // next prepare(): normal settings, current matrix

            const double relaxed = parameters_[activeSolverNum_].relaxed_linear_solver_reduction_;
            const bool ok = retry.converged || retry.reduction < relaxed;
            ++retry_count_;
            if (ok)
                ++retry_success_;
            if (simulator_.gridView().comm().rank() == 0)
                OpmLog::debug(fmt::format("Linear solve retry {}: first solve reduction {:.3e} after {} "
                                          "iterations; rebuilt preconditioner: reduction {:.3e} after {} "
                                          "iterations, {} ({} of {} retries succeeded)",
                                          retry_count_, first_reduction, first_its, retry.reduction,
                                          retry.iterations, ok ? "accepted" : "failed",
                                          retry_success_, retry_count_));
            retry.iterations += first_its;
            result = retry;
        }

        /// Features of the abort policy for the solve about to start, in the
        /// order of train_abort_policy.py (abort_feasibility.py --features
        /// solver): what the linear solver knows about the timestep attempt.
        /// Updates the per-attempt history, so call it once per solve, on all
        /// ranks (with the 2-norm residual it contains a global reduction).
        /// The last five come from the residual r of the state being solved
        /// for: r, r - first r of the attempt, r - previous r, r - smallest r
        /// of the attempt, share of increases.  r = log10 of the right-hand
        /// side's 2-norm (default; overlap rows included, so it depends on the
        /// number of ranks), or with "residual cnv" in the model's .meta file
        /// log10 of Flow's CNV measure (newton_cnv_ratio_, global).
        NeuralAbortPolicy::Features abortFeatures(const bool rebuild)
        {
            constexpr double itsScale = 20.0;  // feature scaling used in training
            constexpr double ageScale = 30.0;
            auto& s = abort_state_;
            const int j = simulator_.problem().iterationContext().iteration();
            if (j == 0) {
                // A new attempt; it starts at the same time as the previous one
                // exactly when that one was chopped.
                const double t = simulator_.time();
                const double dt = simulator_.timeStepSize();
                if (s.have_prev) {
                    const bool chopped = (t == s.attempt_time);
                    s.after_chop = chopped;
                    s.streak = chopped ? s.streak + 1 : 0;
                    s.prev_iters = chopped ? 0.0 : s.attempt_solves / itsScale;
                    s.dt_change = (s.attempt_dt > 0.0 && dt > 0.0)
                        ? std::log10(dt / s.attempt_dt) : 0.0;
                }
                s.have_prev = true;
                s.attempt_time = t;
                s.attempt_dt = dt;
                s.attempt_solves = 0;
                s.its.clear();
                s.res.clear();
            }
            ++s.attempt_solves;
            s.age = rebuild ? 0 : s.age + 1;
            if (j > 0)
                s.its.push_back(cached_linsolver_iters_);
            const bool cnv = abort_policy_
                && abort_policy_->residual() == NeuralAbortPolicy::Residual::Cnv;
            const double resid = cnv
                ? newton_cnv_ratio_
                : std::sqrt(simulator_.gridView().comm().sum(rhs_->two_norm2()));
            s.res.push_back(std::log10(std::max(resid, 1e-30)));

            const double r = s.res.back();
            int ups = 0;
            for (std::size_t i = 1; i < s.res.size(); ++i)
                ups += s.res[i] > s.res[i - 1];
            const double maxIts = s.its.empty() ? 0.0 : *std::ranges::max_element(s.its);
            return {{
                static_cast<float>(j / itsScale),
                static_cast<float>(s.after_chop),
                static_cast<float>(std::min(s.streak, 5) / 5.0),
                static_cast<float>(s.dt_change),
                static_cast<float>(s.prev_iters),
                static_cast<float>(j > 0 ? cached_linsolver_iters_ / itsScale : 0.0),
                static_cast<float>(maxIts / itsScale),
                static_cast<float>(std::min(s.age, 30) / ageScale),
                static_cast<float>(rebuild),
                static_cast<float>(r),
                static_cast<float>(r - s.res.front()),
                static_cast<float>(s.res.size() > 1 ? r - s.res[s.res.size() - 2] : 0.0),
                static_cast<float>(r - *std::ranges::min_element(s.res)),
                static_cast<float>(double(ups) / s.res.size()),
            }};
        }

        /// Ask the abort policy whether to give up on the current timestep
        /// attempt before this solve.  Rank 0 decides and all ranks follow.
        bool decideAbort()
        {
            // Whether this solve would rebuild the CPR setup, queried without
            // consuming the one-shot recreate trigger.
            const bool force_recreate = force_recreate_;
            const bool rebuild = shouldCreateSolver();
            force_recreate_ = force_recreate;
            const auto x = abortFeatures(rebuild);

            // Safety guards, independent of the model.  Aborting causes a chop,
            // and chops make the next attempt's history look doomed, so an
            // unchecked policy can chop itself into flow's cut limit (seen on
            // an unseen deck).  Hence no abort before an attempt's first solve
            // (no evidence from the attempt yet), and none once three attempts
            // in a row have been chopped (flow's own logic takes over).
            // OPM_CPR_ABORT_AFTER_FAILURE=1 adds: none before the run's first
            // linear-solver failure.  Rank 0 decides, so its flag is the one used.
            const bool waiting = abort_after_failure_ && !linear_failure_seen_;
            const bool allowed = simulator_.problem().iterationContext().iteration() > 0
                                 && abort_state_.streak < 3
                                 && !waiting;

            const bool rank0 = (simulator_.gridView().comm().rank() == 0);
            int abort = 0;
            double p = 0.0;
            if (rank0 && allowed) {
                p = abort_policy_->doomProbability(x);
                abort = p > abort_policy_->threshold();
            }
            if (isParallel())
                simulator_.gridView().comm().broadcast(&abort, 1, 0);
            if (abort && rank0) {
                // The inputs follow, so that a run's decisions can be checked
                // against an offline replay of the same features.
                std::string inputs;
                for (const float v : x)
                    inputs += " " + std::to_string(v);
                OpmLog::debug("NeuralAbortPolicy: giving up on the timestep attempt before "
                              "the solve of Newton iteration "
                              + std::to_string(simulator_.problem().iterationContext().iteration())
                              + " (p=" + std::to_string(p) + ") features:" + inputs);
            }
            return abort != 0;
        }

        /// Format the current prm_ config as "type:weight:fine:coarse".
        std::string currentConfigName() const
        {
            const auto& p = prm_[activeSolverNum_];
            return p.template get<std::string>("preconditioner.type",        "cprw")
                 + ":" + p.template get<std::string>("preconditioner.weight_type",   "trueimpes")
                 + ":" + p.template get<std::string>("preconditioner.finesmoother.type", "dilu")
                 + ":" + p.template get<std::string>(
                             "preconditioner.coarsesolver.preconditioner.smoother", "ilu0");
        }

        /// Write one row to the sweep CSV.  total_ms = setup_ms + solve_ms,
        /// where setup is a full rebuild (setup_rebuilt=1) or only the cheap
        /// preconditioner update() when the CPR setup is reused.
        void writeSweepRow(double solve_ms)
        {
            *sweep_log_
                << currentConfigName() << ","
                << last_episode_idx_   << ","
                << int(last_feat_.nl_iteration) << ","
                << last_setup_ms_ + solve_ms << ","
                << last_feat_.dt_days              << ","
                << last_feat_.dt_ratio             << ","
                << last_feat_.nl_residual_norm     << ","
                << last_feat_.nl_residual_reduce   << ","
                << last_feat_.nl_iteration         << ","
                << last_feat_.nnz_per_row          << ","
                << last_feat_.diag_dominance       << ","
                << last_feat_.prev_linsolver_iters << ","
                << last_feat_.prev_solve_failed    << ","
                << last_feat_.time_elapsed_frac    << ","
                << last_feat_.num_cells_log        << ","
                << last_feat_.block_size           << ","
                << (last_setup_rebuilt_ ? 1 : 0)   << ","
                << last_setup_ms_                  << ","
                << solve_ms                        << ","
                << last_feat_.well_density               << ","
                << last_feat_.nl_residual_trend          << ","
                << last_feat_.num_phases                 << ","
                << last_feat_.dt_cut_count               << ","
                << last_feat_.prev2_linsolver_iters      << ","
                << last_feat_.condition_number_estimate  << ","
                << last_feat_.bhp_well_fraction          << ","
                << last_feat_.cnv_ratio                  << ","
                << last_feat_.mb_ratio                   << ","
                << last_feat_.cnv0_ratio                 << ","
                << last_feat_.cnv_contraction            << ","
                << last_feat_.nl_residual_norm_owned     << ","
                << last_feat_.num_cells_owned            << "\n";
            sweep_log_->flush();
        }

        /// Extract solver-state features from the current matrix and simulator state.
        ///
        /// Caching policy:
        ///   nnz_per_row    — permanent; sparsity pattern never changes.
        ///   diag_dominance — recomputed on Newton iter 0 only; stable across iters.
        ///                    Over all owned rows of all ranks, so it does not
        ///                    depend on the partitioning or the rank count.
        CprPolicyFeatures extractFeatures(const Matrix& M)
        {
            CprPolicyFeatures feat;

            const auto& gcomm = simulator_.gridView().comm();

            const double dt_s     = simulator_.timeStepSize();
            feat.dt_days          = dt_s / 86400.0;
            feat.dt_ratio         = (prev_dt_ > 0.0) ? dt_s / prev_dt_ : 1.0;

            // Sum over all local rows, overlap rows included (kept as it was:
            // trained models read it).  nl_residual_norm_owned below is the
            // partition-independent version.
            feat.nl_residual_norm = std::sqrt(gcomm.sum(rhs_->two_norm2()));
            feat.nl_residual_reduce = (prev_residual_norm_ > 0.0)
                                     ? feat.nl_residual_norm / prev_residual_norm_
                                     : 1.0;
            feat.nl_iteration = double(
                simulator_.problem().iterationContext().iteration());

            // Owner cells come first (enforced in the constructor), so the
            // owned rows are [0, numOwned).
            if (cached_owned_rows_ == 0)
                cached_owned_rows_ = detail::numMatrixRowsToUseInSolver(
                    simulator_.vanguard().grid(), true);
            {
                const std::size_t nOwned = std::min(cached_owned_rows_, rhs_->size());
                double local = 0.0;
                for (std::size_t i = 0; i < nOwned; ++i)
                    local += (*rhs_)[i].two_norm2();
                feat.nl_residual_norm_owned = std::sqrt(gcomm.sum(local));
                if (cached_owned_cells_ <= 0.0)
                    cached_owned_cells_ = static_cast<double>(gcomm.sum(nOwned));
                feat.num_cells_owned = cached_owned_cells_;
            }

            // Newton convergence measures of the state being solved for
            // (setNewtonConvergence, global values).  The contraction compares
            // with the previous Newton iteration of the same attempt.
            feat.cnv_ratio = newton_cnv_ratio_;
            feat.mb_ratio = newton_mb_ratio_;
            if (feat.nl_iteration == 0.0) {
                cnv0_ratio_ = newton_cnv_ratio_;
                feat.cnv_contraction = 1.0;
            } else {
                feat.cnv_contraction = (prev_cnv_ratio_ > 0.0)
                    ? newton_cnv_ratio_ / prev_cnv_ratio_ : 1.0;
            }
            feat.cnv0_ratio = cnv0_ratio_;
            prev_cnv_ratio_ = newton_cnv_ratio_;

            // nnz_per_row: sparsity pattern is fixed for the whole simulation.
            if (cached_nnz_per_row_ < 0.0)
                cached_nnz_per_row_ = (M.N() > 0)
                    ? double(M.nonzeroes()) / double(M.N()) : 7.0;
            feat.nnz_per_row = cached_nnz_per_row_;

            // diag_dominance: recompute only on the first Newton step of each
            // timestep when the matrix reflects the latest linearisation.
            // Owner cells come first (enforced in the constructor), so the
            // owned rows are [0, numOwned); overlap rows are skipped so that
            // no cell is counted on more than one rank.
            if (feat.nl_iteration == 0.0) {
                const auto [diag_local, off_local] =
                    computeDiagOffdiagSums(M, std::min(cached_owned_rows_, M.N()));
                const double diag_sum = gcomm.sum(diag_local);
                const double off_sum  = gcomm.sum(off_local);
                cached_diag_dominance_ = (off_sum > 0.0) ? diag_sum / off_sum : 1.0;
            }
            feat.diag_dominance = cached_diag_dominance_;

            // Additional features: linear solver history and problem size.
            feat.prev_linsolver_iters = double(cached_linsolver_iters_);
            feat.prev_solve_failed    = last_solve_failed_ ? 1.0 : 0.0;

            // endTime() and startTime() are absolute (POSIX) times; time() is
            // seconds since the start.
            const double duration = simulator_.endTime() - simulator_.startTime();
            feat.time_elapsed_frac = (duration > 0.0)
                ? std::clamp(simulator_.time() / duration, 0.0, 1.0) : 0.0;

            // Global cell count so num_cells_log matches the serial-sweep value.
            {
                const auto global_N = gcomm.sum(static_cast<std::size_t>(M.N()));
                feat.num_cells_log = (global_N > 0)
                    ? std::log10(static_cast<double>(global_N)) : 1.0;
            }

            feat.block_size = static_cast<double>(Matrix::block_type::rows);

            // well_density: global wells / global cells.
            if (feat.nl_iteration == 0.0) {
                const auto local_wells = static_cast<std::size_t>(
                    simulator_.problem().wellModel().numLocalWells());
                const auto global_wells = gcomm.sum(local_wells);
                const auto global_cells = gcomm.sum(static_cast<std::size_t>(M.N()));
                cached_num_wells_ = static_cast<double>(global_wells);
                cached_global_cells_ = static_cast<double>(global_cells);
            }
            feat.well_density = (cached_global_cells_ > 0.0)
                ? cached_num_wells_ / cached_global_cells_ : 0.0;

            // nl_residual_trend: ratio of the previous two residual norms.
            feat.nl_residual_trend = (prev2_residual_norm_ > 0.0 && prev_residual_norm_ > 0.0)
                ? prev_residual_norm_ / prev2_residual_norm_
                : 1.0;

            // num_phases: count of active fluid phases (1/2/3).
            {
                int np = 0;
                if (FluidSystem::phaseIsActive(FluidSystem::waterPhaseIdx)) ++np;
                if (FluidSystem::phaseIsActive(FluidSystem::oilPhaseIdx))   ++np;
                if (FluidSystem::phaseIsActive(FluidSystem::gasPhaseIdx))   ++np;
                feat.num_phases = static_cast<double>(np);
            }

            // dt_cut_count: consecutive timestep cuts (detected on Newton iter 0).
            // A cut is signalled by dt_ratio < 0.99 at the start of a new timestep.
            if (feat.nl_iteration == 0.0) {
                if (prev_dt_ > 0.0 && feat.dt_ratio < 0.99)
                    dt_cut_count_++;
                else
                    dt_cut_count_ = 0;
            }
            feat.dt_cut_count = static_cast<double>(dt_cut_count_);

            // prev2_linsolver_iters: Krylov iterations two solves ago (trend signal).
            feat.prev2_linsolver_iters = static_cast<double>(prev2_linsolver_iters_);

            // condition_number_estimate: max/min diagonal block norm over sampled rows.
            if (feat.nl_iteration == 0.0)
                cached_condition_number_ = computeConditionEstimate(M);
            feat.condition_number_estimate = cached_condition_number_;

            // bhp_well_fraction: global fraction of wells on BHP control.
            if (feat.nl_iteration == 0.0) {
                const auto& ws = simulator_.problem().wellModel().wellState();
                const int nw = static_cast<int>(ws.numWells());
                int bhp_count = 0;
                for (int w = 0; w < nw; ++w) {
                    const auto& s = ws.well(w);
                    if (s.production_cmode == WellProducerCMode::BHP ||
                        s.injection_cmode  == WellInjectorCMode::BHP)
                        ++bhp_count;
                }
                const int global_nw  = gcomm.sum(nw);
                const int global_bhp = gcomm.sum(bhp_count);
                cached_bhp_well_fraction_ = (global_nw > 0)
                    ? double(global_bhp) / double(global_nw) : 0.0;
            }
            feat.bhp_well_fraction = cached_bhp_well_fraction_;

            return feat;
        }

        /// Local part of diag_dominance: the sum of the diagonal and the sum
        /// of the off-diagonal block Frobenius norms over the first nRows
        /// (owned) block rows.  The caller adds each over the ranks and takes
        /// the ratio.  One pass over the owned part of the matrix, once per
        /// time step.  (Until this change the feature was the mean of the
        /// per-row ratios over the first 200 rows of each rank's local
        /// matrix, of which only rank 0's value reached the model.)
        static std::pair<double, double>
        computeDiagOffdiagSums(const Matrix& M, const std::size_t nRows)
        {
            double diagSum = 0.0, offSum = 0.0;
            for (std::size_t i = 0; i < nRows; ++i) {
                const auto& row = M[i];
                double diagN = 0.0, offN = 0.0;
                for (auto it = row.begin(); it != row.end(); ++it) {
                    const double fn = it->frobenius_norm();
                    if (it.index() == i) diagN += fn;
                    else                  offN  += fn;
                }
                diagSum += diagN;
                offSum  += offN;
            }
            return {diagSum, offSum};
        }

        /// Cheap condition-number proxy: max/min diagonal block norm over sampled rows.
        static double computeConditionEstimate(const Matrix& M)
        {
            const std::size_t nSample = std::min(M.N(), std::size_t(200));
            double maxD = 0.0, minD = std::numeric_limits<double>::max();
            for (std::size_t i = 0; i < nSample; ++i) {
                const auto& row = M[i];
                for (auto it = row.begin(); it != row.end(); ++it) {
                    if (it.index() == i) {
                        const double fn = it->frobenius_norm();
                        maxD = std::max(maxD, fn);
                        minD = std::min(minD, fn);
                    }
                }
            }
            return (minD > 0.0) ? maxD / minD : 1.0;
        }

        /// Run the neural policy and update prm_ for the upcoming solver build.
        ///
        /// Three-tier optimisation:
        ///   Tier 1 — early exit when the solver won't be rebuilt (prm_ is not
        ///            re-read by the preconditioner update() path).
        ///   Tier 2 — skip all tree manipulation when the predicted config is
        ///            identical to the one already in prm_.
        ///   Tier 3 — patch only the 1–3 changed fields when the preconditioner
        ///            type is unchanged, rather than rebuilding all 30+ nodes.
        void applyNeuralPolicy(const CprPolicyFeatures& feat)
        {
            // Tier 1: prm_ will not be re-read if we are not about to create a
            // new solver object.  Skip early.  shouldCreateSolver() consumes the
            // one-shot force_recreate_ trigger, which prepareFlexibleSolver()
            // must still see, so restore it.
            const bool force_recreate = force_recreate_;
            const bool create = shouldCreateSolver();
            force_recreate_ = force_recreate;
            if (!create)
                return;

            if (amg_mode_) {
                applyAmgChoice(*neural_policy_, min_gain_, feat);
                return;
            }

            applyVariantChoice(feat);

            // The variant's tree is final now (patched, rebuilt or unchanged);
            // set the AMG parameters on it.
            if (amg_policy_)
                applyAmgChoice(*amg_policy_, amg_min_gain_, feat);
        }

        /// Choose the AMG parameter levels for the setup about to be built;
        /// the default levels after a failed solve.  Rank 0 decides, all ranks
        /// apply the same.
        void applyAmgChoice(const NeuralCprPolicy& policy, float min_gain,
                            const CprPolicyFeatures& feat)
        {
            const bool rank0 = (simulator_.gridView().comm().rank() == 0);
            int choice[2] = {0, 0};
            float gain = 0.0f;
            bool outside = false;
            double distance = 0.0;
            // OPM_NEURAL_CPR_AMG_AFTER_FAILURE=1: defaults until the first
            // linear-solver failure of the run.
            const bool waiting = amg_after_failure_ && !linear_failure_seen_;
            if (rank0 && !last_solve_failed_ && !waiting) {
                const auto [d, t] = policy.chooseAmgAnchored(feat, min_gain, &gain,
                                                             &outside, &distance);
                choice[0] = d;
                choice[1] = t;
            }
            if (isParallel())
                simulator_.gridView().comm().broadcast(choice, 2, 0);
            const std::string amg = "preconditioner.coarsesolver.preconditioner.";
            auto& prm = prm_[activeSolverNum_];
            prm.put(amg + "prolongationdamping", NeuralCprPolicy::kAmgDamping[choice[0]]);
            prm.put(amg + "coarsenTarget", NeuralCprPolicy::kAmgCoarsenTarget[choice[1]]);
            if (rank0)
                OpmLog::debug("NeuralCprPolicy AMG decision damping="
                              + std::to_string(NeuralCprPolicy::kAmgDamping[choice[0]])
                              + " coarsenTarget="
                              + std::to_string(NeuralCprPolicy::kAmgCoarsenTarget[choice[1]])
                              + " gain=" + std::to_string(gain)
                              + (last_solve_failed_ ? " (after a failed solve: defaults)" : "")
                              + (waiting && !last_solve_failed_
                                 ? " (waiting for the first linear-solver failure: defaults)" : "")
                              + (policy.hasGuard()
                                 ? " guard_distance=" + std::to_string(distance)
                                   + (outside ? " outside_training_range" : "")
                                 : ""));
        }

        /// Choose the CPR variant for the setup about to be built and update
        /// prm_ for it.
        void applyVariantChoice(const CprPolicyFeatures& feat)
        {
            const bool rank0 = (simulator_.gridView().comm().rank() == 0);

            // Softmax confidence (classifier) or predicted log-cost gain over
            // the anchor (anchored cost-model mode); used for logging.
            float score = 0.0f;
            CprPolicyAction cfg;
            if (anchored_mode_) {
                // Stay on the anchor (the default solver) unless another config
                // is predicted cheaper by more than min_gain_, and return to it
                // after a failed solve.  Each decision is made afresh, so a poor
                // choice does not persist.  Rank 0 decides and broadcasts, since
                // ranks predicting from their own partitions could disagree.
                int label = anchor_label_;
                if (rank0 && !last_solve_failed_)
                    label = neural_policy_->chooseAnchored(feat, anchor_label_,
                                                           min_gain_, &score);
                if (isParallel())
                    simulator_.gridView().comm().broadcast(&label, 1, 0);
                cfg = NeuralCprPolicy::actionFromLabel(label);
            } else {
                cfg = neural_policy_->predict(feat, &score);

                // On a failed previous solve revert to the default solver.
                if (last_solve_failed_)
                    cfg = NeuralCprPolicy::actionFromLabel(anchor_label_);

                // In a parallel run each MPI rank predicts from its own local
                // matrix partition, so ranks can independently arrive at
                // different configs.  Rank 0 is authoritative: encode its
                // decision as a label 0-23, or -1 (below-threshold / keep current
                // config), then broadcast so every rank applies the same
                // preconditioner structure.  Without this, ranks build mismatched
                // solver objects and deadlock in AMG / overlap setup.
                if (isParallel()) {
                    int label = -1;
                    if (rank0 && (!policy_cfg_valid_ || score >= confidence_threshold_))
                        label = policyLabel(cfg);
                    simulator_.gridView().comm().broadcast(&label, 1, 0);
                    if (label < 0)
                        return;
                    cfg = NeuralCprPolicy::actionFromLabel(label);
                } else {
                    // Serial path: keep existing threshold check.
                    if (policy_cfg_valid_ && score < confidence_threshold_)
                        return;
                }
            }

            const bool policy_changed = !policy_cfg_valid_ || !(cfg == last_policy_cfg_);
            if (rank0) {
                OpmLog::debug("NeuralCprPolicy decision label_"
                              + std::to_string(policyLabel(cfg))
                              + (anchored_mode_ ? " gain=" : " confidence=")
                              + std::to_string(score)
                              + " changed=" + std::string(policy_changed ? "yes" : "no")
                              + " " + policyLogStr(cfg));
            }

            // Tier 2: config unchanged — nothing to do.
            if (!policy_changed)
                return;

            const double tol   = prm_[activeSolverNum_].template
                                 get<double>("tol",     0.005);
            const int  maxiter = prm_[activeSolverNum_].template
                                 get<int>("maxiter", 20);

            if (policy_cfg_valid_ && cfg.use_cprw == last_policy_cfg_.use_cprw) {
                // Tier 3: same preconditioner type — patch only the changed keys.
                NeuralCprPolicy::updatePropertyTreeInPlace(
                    cfg, last_policy_cfg_, prm_[activeSolverNum_]);
            } else {
                // Full rebuild needed (first call or type switch).
                // If the preconditioner type changed, the existing FlexibleSolver
                // object cannot be reused — force recreation.
                if (policy_cfg_valid_
                    && !flexibleSolver_.empty()
                    && flexibleSolver_[activeSolverNum_].solver_)
                {
                    flexibleSolver_[activeSolverNum_].solver_.reset();
                }
                prm_[activeSolverNum_] = NeuralCprPolicy::configToPropertyTree(
                                             cfg, tol, maxiter);
            }

            if (simulator_.gridView().comm().rank() == 0)
                OpmLog::debug("NeuralCprPolicy: " + policyLogStr(cfg));

            last_policy_cfg_    = cfg;
            policy_cfg_valid_   = true;
        }

        static std::string policyLogStr(const CprPolicyAction& a)
        {
            return std::string(a.use_cprw ? "cprw" : "cpr")
                   + " weight=" + NeuralCprPolicy::weightTypeStr(a.weight_type)
                   + " fine="   + NeuralCprPolicy::fineSmootherStr(a.fine_smoother)
                   + " coarse=" + NeuralCprPolicy::coarseSmootherStr(a.coarse_smoother);
        }

        static int policyLabel(const CprPolicyAction& a)
        {
            const int dec = static_cast<int>(a.weight_type);
            const int cprw = a.use_cprw ? 1 : 0;
            const int fine = (a.fine_smoother == CprSmoother::DILU) ? 1 : 0;
            const int coarse = (a.coarse_smoother == CprSmoother::DILU) ? 1 : 0;
            return dec * 8 + cprw * 4 + fine * 2 + coarse;
        }

        void setActiveSolver(const int num) override
        {
            if (num > static_cast<int>(prm_.size()) - 1) {
                OPM_THROW(std::logic_error, "Solver number " + std::to_string(num) + " not available.");
            }
            activeSolverNum_ = num;
            if (simulator_.gridView().comm().rank() == 0) {
                OpmLog::debug("Active solver = " + std::to_string(activeSolverNum_)
                              + " (" + parameters_[activeSolverNum_].linsolver_ + ")");
            }
        }

        int numAvailableSolvers() const override
        {
            return flexibleSolver_.size();
        }

        void initPrepare(const Matrix& M, Vector& b)
        {
            // matrix_ starts out null, so this also covers the first call.
            const bool matrix_changed = &M != matrix_;

            if (matrix_changed) {
                // The matrix object is no longer the one the solver was built
                // for, so the solver has to be rebuilt rather than updated.
                force_recreate_ = true;

                // model will not change the matrix object. Hence simply store a pointer
                // to the original one with a deleter that does nothing.
                // Outch! We need to be able to scale the linear system! Hence const_cast
                matrix_ = const_cast<Matrix*>(&M);

                useWellConn_ = Parameters::Get<Parameters::MatrixAddWellContributions>();
                // setup sparsity pattern for jacobi matrix for preconditioner (only used for openclSolver)
            }
            rhs_ = &b;

            // TODO: check all solvers, not just one.
            // We use lower case as the internal canonical representation of solver names
            std::string type = prm_[activeSolverNum_].template get<std::string>("preconditioner.type", "paroverilu0");
            std::ranges::transform(type, type.begin(), ::tolower);
            if (isParallel() && type != "paroverilu0") {
                detail::makeOverlapRowsInvalid(getMatrix(), overlapRows_);
            }
        }

        void prepare(const SparseMatrixAdapter& M, Vector& b) override
        {
            prepare(M.istlMatrix(), b);
        }

        void prepare(const Matrix& M, Vector& b) override
        {
            OPM_TIMEBLOCK(istlSolverPrepare);
            try {
                initPrepare(M, b);

                if (sweep_mode_) {
                    // Sweep mode: record features; use static --linear-solver config.
                    last_feat_        = extractFeatures(M);
                    last_episode_idx_ = simulator_.episodeIndex();
                    // Keep prev_* in sync so dt_ratio and nl_residual_reduce are
                    // meaningful on the next Newton step (done identically in
                    // policy mode below).
                    prev_dt_             = simulator_.timeStepSize();
                    prev2_residual_norm_ = prev_residual_norm_;          // shift history
                    prev_residual_norm_  = last_feat_.nl_residual_norm;
                    auto t0 = std::chrono::steady_clock::now();
                    prepareFlexibleSolver();
                    last_setup_ms_ = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                } else {
                    if (neural_policy_) {
                        // Extract features and keep prev_* in sync on every
                        // solve, exactly as in sweep mode, so the policy sees
                        // features computed the way its training data was.
                        const CprPolicyFeatures feat = extractFeatures(M);
                        applyNeuralPolicy(feat);
                        prev_dt_             = simulator_.timeStepSize();
                        prev2_residual_norm_ = prev_residual_norm_;   // shift history
                        prev_residual_norm_  = feat.nl_residual_norm;
                    }
                    // Giving up skips the setup too: solve() fails at once.
                    abort_now_ = abort_policy_ && decideAbort();
                    if (!abort_now_)
                        prepareFlexibleSolver();
                }
            }
            catch (const Dune::MatrixBlockError&) {
                // Construction or update may have left a partial preconditioner.
                // Rebuild it on the next attempt, independently of state rollback.
                eraseMatrix();
                // A singular matrix block found while building the
                // preconditioner is recoverable: rethrow it unchanged so that
                // the adaptive time stepping can chop the time step instead of
                // aborting the run.
                throw;
            }
            OPM_CATCH_AND_RETHROW_AS_CRITICAL_ERROR("This is likely due to a faulty linear solver JSON specification. Check for errors related to missing nodes.");
        }


        void setResidual(Vector& /* b */) override
        {
            // rhs_ = &b; // Must be handled in prepare() instead.
        }

        void setNewtonConvergence(double cnv_ratio, double mb_ratio) override
        {
            newton_cnv_ratio_ = cnv_ratio;
            newton_mb_ratio_ = mb_ratio;
        }

        void getResidual(Vector& b) const override
        {
            b = *rhs_;
        }

        void setMatrix(const SparseMatrixAdapter& /* M */) override
        {
            // matrix_ = &M.istlMatrix(); // Must be handled in prepare() instead.
        }

        int getSolveCount() const override {
            return solveCount_;
        }

        void resetSolveCount() {
            solveCount_ = 0;
        }

        bool solve(Vector& x) override
        {
            OPM_TIMEBLOCK(istlSolverSolve);
            ++solveCount_;
            if (abort_now_) {
                // The abort policy gave this solve an iteration budget of zero.
                // Fail it the way a solve that hits maxiter fails, so flow chops
                // the timestep now instead of after more doomed iterations.
                abort_now_ = false;
                iterations_ = 0;
                last_solve_failed_ = true;
                OPM_THROW_NOLOG(NumericalProblem,
                                "Convergence failure for linear solver "
                                "(neural abort policy gave up on the timestep attempt).");
            }
            // Write linear system if asked for.
            const int verbosity = prm_[activeSolverNum_].get("verbosity", 0);
            const bool write_matrix = verbosity > 10;
            if (write_matrix) {
                Helper::writeSystem(simulator_, //simulator is only used to get names
                                    getMatrix(),
                                    *rhs_,
                                    comm_.get());
            }

            // Solve system.  apply() overwrites the right-hand side, so keep
            // the start of the solve for a retry (OPM_CPR_RETRY_MAXITER).
            std::optional<Vector> x0, b0;
            if (retry_maxiter_ > 0) {
                x0.emplace(x);
                b0.emplace(*rhs_);
            }
            Dune::InverseOperatorResult result;
            {
                OPM_TIMEBLOCK(flexibleSolverApply);
                assert(flexibleSolver_[activeSolverNum_].solver_);
                auto t0 = std::chrono::steady_clock::now();
                if (linabort_monitor_) {
                    double linabort_prob = 0.0;
                    armLinearSolveMonitor(linabort_prob);
                    try {
                        flexibleSolver_[activeSolverNum_].solver_->apply(x, *rhs_, result);
                    }
                    catch (...) {
                        detail::linearSolveMonitor().active = false;
                        detail::linearSolveMonitor().stop = nullptr;
                        throw;
                    }
                    finishLinearSolveMonitor(result, linabort_prob);
                }
                else {
                    flexibleSolver_[activeSolverNum_].solver_->apply(x, *rhs_, result);
                }
                if (sweep_log_) {
                    double solve_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    writeSweepRow(solve_ms);
                }
            }
            if (retry_maxiter_ > 0 && !result.converged
                && result.reduction >= parameters_[activeSolverNum_].relaxed_linear_solver_reduction_) {
                retrySolve(x, *x0, *b0, result);
            }

            iterations_              = result.iterations;
            prev2_linsolver_iters_   = cached_linsolver_iters_;  // shift history
            // A solve the linear abort policy ended would have run to the cap:
            // the other policies' inputs see the cap, as without the policy.
            cached_linsolver_iters_  = linabort_stopped_
                ? prm_[activeSolverNum_].template get<int>("maxiter", result.iterations)
                : result.iterations;

            // Check convergence, iterations etc.  checkConvergence() throws for
            // a hard failure, so set the flag on that path too; otherwise the
            // next prepare() sees prev_solve_failed = 0 after a chopped attempt
            // and the policies' "defaults after a failed solve" never applies.
            // OPM_NEURAL_CPR_DEFAULTS_AFTER_FAILURE=0 leaves the flag unchanged
            // on that path, as 4d2e7cb4c did.
            try {
                last_solve_failed_ = !checkConvergence(result);
            }
            catch (...) {
                if (defaults_after_failure_)
                    last_solve_failed_ = true;
                noteLinearFailure();
                throw;
            }
            if (last_solve_failed_)
                noteLinearFailure();
            return !last_solve_failed_;
        }

        /// A linear solve failed (not a give-up of the abort policy, which
        /// throws before the convergence check).  The first one switches on the
        /// AMG model under OPM_NEURAL_CPR_AMG_AFTER_FAILURE=1 and the abort
        /// policy under OPM_CPR_ABORT_AFTER_FAILURE=1.
        void noteLinearFailure()
        {
            if (linear_failure_seen_)
                return;
            linear_failure_seen_ = true;
            if (amg_after_failure_ && simulator_.gridView().comm().rank() == 0)
                OpmLog::info("NeuralCprPolicy: first linear-solver failure at day "
                             + std::to_string(simulator_.time() / 86400.0)
                             + "; the AMG model decides from the next setup on");
            if (abort_after_failure_ && simulator_.gridView().comm().rank() == 0)
                OpmLog::info("NeuralAbortPolicy: first linear-solver failure at day "
                             + std::to_string(simulator_.time() / 86400.0)
                             + "; the abort policy may give up from the next solve on");
        }


        /// Solve the system of linear equations Ax = b, with A being the
        /// combined derivative matrix of the residual and b
        /// being the residual itself.
        /// \param[in] residual   residual object containing A and b.
        /// \return               the solution x

        /// \copydoc NewtonIterationBlackoilInterface::iterations
        int iterations () const override { return iterations_; }

        /// \copydoc NewtonIterationBlackoilInterface::parallelInformation
        const std::any& parallelInformation() const { return parallelInformation_; }

        const CommunicationType* comm() const override { return comm_.get(); }

        void setDomainIndex(const int index)
        {
            domainIndex_ = index;
        }

        bool isNlddLocalSolver() const
        {
            return parameters_[activeSolverNum_].is_nldd_local_solver_;
        }

    protected:
#if HAVE_MPI
        using Comm = Dune::OwnerOverlapCopyCommunication<int, int>;
#endif

        bool checkConvergence(const Dune::InverseOperatorResult& result) const
        {
            return AbstractISTLSolver<SparseMatrixAdapter, Vector>::checkConvergence(result, parameters_[activeSolverNum_]);
        }

        bool isParallel() const {
#if HAVE_MPI
            return !forceSerial_ && comm_->communicator().size() > 1;
#else
            return false;
#endif
        }

        void prepareFlexibleSolver()
        {
            OPM_TIMEBLOCK(flexibleSolverPrepare);
            if (shouldCreateSolver()) {
                if (!useWellConn_) {
                    if (isNlddLocalSolver()) {
                        auto wellOp = std::make_unique<DomainWellModelAsLinearOperator<WellModel, Vector, Vector>>(simulator_.problem().wellModel());
                        wellOp->setDomainIndex(domainIndex_);
                        flexibleSolver_[activeSolverNum_].wellOperator_ = std::move(wellOp);
                    }
                    else {
                        auto wellOp = std::make_unique<WellModelOperator>(simulator_.problem().wellModel());
                        flexibleSolver_[activeSolverNum_].wellOperator_ = std::move(wellOp);
                    }
                }
                std::function<Vector()> weightCalculator
                    = this->getWeightsCalculator(prm_[activeSolverNum_], pressureIndex);
                OPM_TIMEBLOCK(flexibleSolverCreate);
                last_setup_rebuilt_ = true;
                // The neural AMG policy replaces the tree at its decisions, so
                // the key is set at every creation.
                if (linabort_monitor_)
                    prm_[activeSolverNum_].put("monitor_norms", true);
                flexibleSolver_[activeSolverNum_].create(getMatrix(),
                                                         isParallel(),
                                                         prm_[activeSolverNum_],
                                                         pressureIndex,
                                                         weightCalculator,
                                                         forceSerial_,
                                                         comm_.get());
                numWellEquations_ = this->numWellEquations();
            }
            else
            {
                OPM_TIMEBLOCK(flexibleSolverUpdate);
                last_setup_rebuilt_ = false;
                flexibleSolver_[activeSolverNum_].pre_->update();
            }
        }


        /// Number of extra equations the well operator contributes.
        int numWellEquations() const
        {
            return useWellConn_
                ? 0
                : simulator_.problem().wellModel().numLocalWellsEnd();
        }

        /// Return true if we should (re)create the whole solver,
        /// instead of just calling update() on the preconditioner.
        bool shouldCreateSolver() const
        {
            // Decide if we should recreate the solver or just do
            // a minimal preconditioner update.
            if (force_recreate_) {
                force_recreate_ = false; // one-shot trigger set by initPrepare
                return true;
            }

            if (flexibleSolver_.empty()) {
                return true;
            }

            if (!flexibleSolver_[activeSolverNum_].solver_) {
                return true;
            }

            // The CPRW coarse system reserves a row per well, so its size is
            // fixed when the solver is built.  A well drilled by an ACTIONX
            // block changes the well count mid-run; updating in place would
            // then write past the end of the coarse matrix.
            if (this->numWellEquations() != numWellEquations_) {
                return true;
            }

            if (flexibleSolver_[activeSolverNum_].pre_->hasPerfectUpdate()) {
                return false;
            }

            // For AMG based preconditioners, the hierarchy depends on the matrix values
            // so it is recreated at certain intervals
            if (this->parameters_[activeSolverNum_].cpr_reuse_setup_ == 0) {
                // Always recreate solver.
                return true;
            }
            if (this->parameters_[activeSolverNum_].cpr_reuse_setup_ == 1) {
                // Recreate solver on the first iteration of every timestep.
                return this->simulator_.problem().iterationContext().isFirstGlobalIteration();
            }
            if (this->parameters_[activeSolverNum_].cpr_reuse_setup_ == 2) {
                // Recreate solver if the last solve used more than 10 iterations.
                return this->iterations() > 10;
            }
            if (this->parameters_[activeSolverNum_].cpr_reuse_setup_ == 3) {
                // Never recreate the solver
                return false;
            }
            if (this->parameters_[activeSolverNum_].cpr_reuse_setup_ == 4) {
                // Recreate solver every 'step' solve calls.
                const int step = this->parameters_[activeSolverNum_].cpr_reuse_interval_;
                const bool create = ((solveCount_ % step) == 0);
                return create;
            }
            // If here, we have an invalid parameter.
            const bool on_io_rank = (simulator_.gridView().comm().rank() == 0);
            std::string msg = "Invalid value: " + std::to_string(this->parameters_[activeSolverNum_].cpr_reuse_setup_)
                + " for --cpr-reuse-setup parameter, run with --help to see allowed values.";
            if (on_io_rank) {
                OpmLog::error(msg);
            }
            throw std::runtime_error(msg);

            return false;
        }


        // Weights to make approximate pressure equations.
        // Calculated from the storage terms (only) of the
        // conservation equations, ignoring all other terms.
        std::function<Vector()> getWeightsCalculator(const PropertyTree& prm,
                                                     std::size_t pressIndex) const
        {
            std::function<Vector()> weightsCalculator;

            using namespace std::string_literals;

            auto preconditionerType = prm.get("preconditioner.type"s, "cpr"s);
            // We use lower case as the internal canonical representation of solver names
            std::ranges::transform(preconditionerType, preconditionerType.begin(), ::tolower);
            if (preconditionerType == "cpr" || preconditionerType == "cprt"
                || preconditionerType == "cprw" || preconditionerType == "cprwt") {
                const bool transpose = preconditionerType == "cprt" || preconditionerType == "cprwt";
                const bool enableThreadParallel = this->parameters_[0].cpr_weights_thread_parallel_;
                const auto weightsType = prm.get("preconditioner.weight_type"s, "quasiimpes"s);
                if (weightsType == "quasiimpes") {
                    // Use the current matrix: preconditioner updates call this
                    // without rebuilding the solver.
                    weightsCalculator = [this, transpose, pressIndex, enableThreadParallel]() {
                        return Amg::getQuasiImpesWeights<Matrix, Vector>(
                            getMatrix(), pressIndex, transpose, enableThreadParallel);
                    };
                } else if ( weightsType == "trueimpes" ) {
                    weightsCalculator =
                        [this, pressIndex, enableThreadParallel]
                        {
                            Vector weights(rhs_->size());
                            ElementContext elemCtx(simulator_);
                            Amg::getTrueImpesWeights(pressIndex,
                                                     weights,
                                                     elemCtx,
                                                     simulator_.model(),
                                                     *element_chunks_,
                                                     enableThreadParallel
                            );
                            return weights;
                        };
                } else if  (weightsType == "trueimpesanalytic" ) {
                    weightsCalculator =
                        [this, pressIndex, enableThreadParallel]
                        {
                            Vector weights(rhs_->size());
                            ElementContext elemCtx(simulator_);
                            Amg::getTrueImpesWeightsAnalytic(pressIndex,
                                                             weights,
                                                             elemCtx,
                                                             simulator_.model(),
                                                             *element_chunks_,
                                                             enableThreadParallel
                            );
                            return weights;
                        };
                } else {
                    OPM_THROW(std::invalid_argument,
                              "Weights type " + weightsType +
                              "not implemented for cpr."
                              " Please use quasiimpes, trueimpes or trueimpesanalytic.");
                }
            }
            return weightsCalculator;
        }


        Matrix& getMatrix()
        {
            return *matrix_;
        }

        const Matrix& getMatrix() const
        {
            return *matrix_;
        }

        const Simulator& simulator_;
        mutable int iterations_;
        mutable int solveCount_;
        std::any parallelInformation_;

        // non-const to be able to scale the linear system
        Matrix* matrix_;
        Vector *rhs_;

        int activeSolverNum_ = 0;
        std::vector<detail::FlexibleSolverInfo<Matrix,Vector,CommunicationType>> flexibleSolver_;
        std::vector<int> overlapRows_;
        std::vector<int> interiorRows_;

        int domainIndex_ = -1;

        // Number of well equations the current solver was built for, or -1 if
        // no solver has been built yet.  See shouldCreateSolver().
        int numWellEquations_ = -1;

        bool useWellConn_;

        std::vector<FlowLinearSolverParameters> parameters_;
        bool forceSerial_ = false;
        std::vector<PropertyTree> prm_;

        std::shared_ptr< CommunicationType > comm_;
        std::unique_ptr<ElementChunksType> element_chunks_;
        // set when initPrepare detects a different matrix object; cleared by
        // shouldCreateSolver() (hence mutable in an otherwise const query)
        mutable bool force_recreate_ = false;

        // Neural CPR policy members
        std::unique_ptr<NeuralCprPolicy> neural_policy_;
        float           confidence_threshold_ = 0.6f;  ///< min softmax prob to allow a config switch
        bool            anchored_mode_        = false; ///< cost-model decisions (OPM_NEURAL_CPR_MIN_GAIN)
        float           min_gain_             = 0.05f; ///< log-cost gain needed to leave the anchor
        int             anchor_label_         = 12;    ///< flow-default solver (8 on decks without wells)
        bool            amg_mode_             = false; ///< choose AMG parameters (OPM_NEURAL_CPR_ACTIONS=amg)
        /// AMG-parameter model run after the variant model (OPM_NEURAL_CPR_AMG_WEIGHTS)
        std::unique_ptr<NeuralCprPolicy> amg_policy_;
        float           amg_min_gain_         = 0.05f; ///< its min gain (OPM_NEURAL_CPR_AMG_MIN_GAIN)
        bool            last_solve_failed_    = false;
        /// OPM_NEURAL_CPR_DEFAULTS_AFTER_FAILURE (false = as 4d2e7cb4c: a throwing
        /// failure does not set last_solve_failed_)
        bool            defaults_after_failure_ = true;
        /// OPM_NEURAL_CPR_AMG_AFTER_FAILURE: the AMG model waits for the first
        /// linear-solver failure
        bool            amg_after_failure_    = false;
        bool            linear_failure_seen_  = false;  ///< a linear solve of this run failed (abort give-ups excluded)
        bool            policy_cfg_valid_     = false;  ///< true once last_policy_cfg_ is set
        CprPolicyAction last_policy_cfg_;               ///< last action written into prm_
        double          prev_dt_              = 0.0;    ///< dt from the previous prepare() call (s)
        double          prev_residual_norm_   = 0.0;    ///< rhs norm from the previous prepare() call
        double          prev2_residual_norm_  = 0.0;    ///< rhs norm from two prepare() calls ago
        int             cached_linsolver_iters_  = 0;  ///< Krylov iterations from last solve()
        int             prev2_linsolver_iters_   = 0;  ///< Krylov iterations two solves ago
        int             dt_cut_count_            = 0;  ///< consecutive timestep cuts
        double          newton_cnv_ratio_        = 1.0; ///< setNewtonConvergence(): max CNV / tolerance
        double          newton_mb_ratio_         = 1.0; ///< setNewtonConvergence(): max mass balance / tolerance
        double          cnv0_ratio_              = 1.0; ///< newton_cnv_ratio_ at Newton iteration 0 of the attempt
        double          prev_cnv_ratio_          = 0.0; ///< newton_cnv_ratio_ at the previous prepare()

        // Feature caches (avoid recomputing invariants)
        mutable double cached_nnz_per_row_         = -1.0;  ///< permanent after first call
        mutable double cached_diag_dominance_       =  1.0;  ///< refreshed on Newton iter 0
        mutable std::size_t cached_owned_rows_      =  0;    ///< owned (interior) rows of this rank, set once
        mutable double cached_owned_cells_          =  0.0;  ///< owned rows summed over the ranks, set once
        mutable double cached_num_wells_            =  0.0;  ///< global well count, refreshed on iter 0
        mutable double cached_global_cells_         =  0.0;  ///< global cell count, refreshed on iter 0
        mutable double cached_condition_number_     =  1.0;  ///< refreshed on Newton iter 0
        mutable double cached_bhp_well_fraction_    =  0.0;  ///< refreshed on Newton iter 0

        // Sweep logging (OPM_CPR_SWEEP_LOG)
        std::unique_ptr<std::ofstream> sweep_log_;  // rank 0 only
        bool sweep_mode_ = false;                   // set on all ranks
        CprPolicyFeatures last_feat_{};          ///< features from last extractFeatures()
        int               last_episode_idx_ = 0; ///< simulator episode index at last prepare()
        double            last_setup_ms_    = 0.0; ///< prepareFlexibleSolver() wall time (ms)
        bool              last_setup_rebuilt_ = false; ///< last prepareFlexibleSolver() rebuilt the solver

        // Failed-solve retry (OPM_CPR_RETRY_MAXITER)
        int retry_maxiter_ = 0;   ///< iteration budget of the retry; 0 = off
        int retry_count_ = 0;     ///< failed solves retried so far
        int retry_success_ = 0;   ///< retries that met the relaxed tolerance

        // Neural abort inside the linear solve (OPM_CPR_LINABORT_MODEL / _LOG)
        std::unique_ptr<NeuralLinearAbortPolicy> linabort_policy_;
        std::unique_ptr<std::ofstream> linabort_log_;   ///< rank 0 only
        bool linabort_monitor_ = false;    ///< the solver's residual norms are recorded
        bool linabort_stopped_ = false;    ///< the policy ended the last solve
        long linabort_stops_ = 0;          ///< solves ended by the policy so far
        double linabort_attempt_r0_ = 0.0; ///< start residual of the attempt's first solve

        // Neural early-abort policy (OPM_CPR_ABORT_MODEL)
        std::unique_ptr<NeuralAbortPolicy> abort_policy_;
        /// OPM_CPR_ABORT_AFTER_FAILURE: the abort policy waits for the first
        /// linear-solver failure
        bool abort_after_failure_ = false;
        bool abort_now_ = false;  ///< prepare() decided to give up on this attempt
        struct AbortState {
            bool   have_prev = false;     ///< an earlier attempt exists
            bool   after_chop = false;    ///< the previous attempt was chopped
            int    streak = 0;            ///< consecutive chopped attempts before this one
            int    attempt_solves = 0;    ///< solves so far in this attempt
            int    age = 0;               ///< solves since the CPR setup was rebuilt
            double attempt_time = 0.0;    ///< start time of this attempt (s)
            double attempt_dt = 0.0;      ///< step size of this attempt (s)
            double dt_change = 0.0;       ///< log10 of step size over the previous attempt's
            double prev_iters = 0.0;      ///< Newton iterations of the previous attempt / 20
            std::vector<double> its;      ///< linear iterations of this attempt's solves
            std::vector<double> res;      ///< log10 residual norms of this attempt's solves
        } abort_state_;
    }; // end ISTLSolver

} // namespace Opm

#endif // OPM_ISTLSOLVER_HEADER_INCLUDED
