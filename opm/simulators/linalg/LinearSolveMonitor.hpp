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

#ifndef OPM_LINEAR_SOLVE_MONITOR_HPP
#define OPM_LINEAR_SOLVE_MONITOR_HPP

#include <dune/istl/scalarproducts.hh>
#include <dune/istl/solvercategory.hh>

#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace Opm::detail {

/// The residual norms of the linear solve in progress, as the Krylov solver's
/// convergence checks see them (BiCGSTAB: one at the start and one after each
/// half iteration, so entry 2k is the residual after k iterations).
///
/// One object per process.  ISTLSolver arms it around the solve of the full
/// system; the scalar product of that solver (MonitoredScalarProduct) fills it.
/// The norms are global (the parallel scalar product reduces over the ranks),
/// so every rank holds the same history and a deterministic stop() gives the
/// same answer on every rank.
struct LinearSolveMonitor
{
    bool active = false;                 ///< a monitored solve is in progress
    bool stopped = false;                ///< stop() asked to end this solve
    std::vector<double> norms;           ///< residual norms of this solve so far
    /// Asked after every convergence check; true ends the solve.
    std::function<bool(const std::vector<double>&)> stop;
};

inline LinearSolveMonitor& linearSolveMonitor()
{
    static LinearSolveMonitor monitor;
    return monitor;
}

/// A scalar product that reports the norms it computes to the process's
/// LinearSolveMonitor.  When the monitor's stop() asks to end the solve, norm()
/// returns zero: the Krylov solver then takes its ordinary exit, as if it had
/// converged, and ISTLSolver, which reads monitor.stopped, reports the solve
/// as failed.  Dot products pass through unchanged, so an unstopped solve is
/// bit for bit the solve without the monitor.
template <class X>
class MonitoredScalarProduct : public Dune::ScalarProduct<X>
{
public:
    using field_type = typename Dune::ScalarProduct<X>::field_type;
    using real_type = typename Dune::ScalarProduct<X>::real_type;

    explicit MonitoredScalarProduct(std::shared_ptr<Dune::ScalarProduct<X>> sp)
        : sp_(std::move(sp))
    {}

    field_type dot(const X& x, const X& y) const override
    {
        return sp_->dot(x, y);
    }

    real_type norm(const X& x) const override
    {
        const real_type n = sp_->norm(x);
        auto& monitor = linearSolveMonitor();
        if (monitor.active && !monitor.stopped) {
            monitor.norms.push_back(static_cast<double>(n));
            if (monitor.stop && monitor.stop(monitor.norms)) {
                monitor.stopped = true;
                return real_type(0);
            }
        }
        return n;
    }

    Dune::SolverCategory::Category category() const override
    {
        return sp_->category();
    }

private:
    std::shared_ptr<Dune::ScalarProduct<X>> sp_;
};

} // namespace Opm::detail

#endif // OPM_LINEAR_SOLVE_MONITOR_HPP
