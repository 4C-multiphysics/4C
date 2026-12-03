// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_config.hpp"

#include "4C_reduced_lung_newton_sparse.hpp"

#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_sparseoperator.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_linear_solver_method_linalg.hpp"
#include "4C_reduced_lung_system.hpp"
#include "4C_utils_exceptions.hpp"

#include <map>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  NewtonSparse::NewtonSparse(const NewtonSparseContext& context)
      : system_(context.system),
        x_solution_(context.x),
        jacobian_(context.jacobian),
        jacobian_target_(context.jacobian),
        linear_solver_(std::make_shared<Core::LinAlg::Solver>(context.linear_solver_parameters,
            context.comm, context.solver_params_callback, Core::IO::Verbositylevel::minimal))
  {
    initialize_linearization(system_, jacobian_target_);
    jacobian_target_.complete_pattern();

    Teuchos::ParameterList nox_params = create_nox_parameter_list(context.dynamics);

    NOX::Nln::Adapter::ResidualCallback residual_callback =
        [this](const Core::LinAlg::Vector<double>& x_vec, Core::LinAlg::Vector<double>& rhs,
            NOX::Nln::FillType fill_type) -> bool { return this->residual(x_vec, rhs, fill_type); };

    NOX::Nln::Adapter::JacobianCallback jacobian_callback =
        [this](const Core::LinAlg::Vector<double>& x_vec, Core::LinAlg::SparseOperator& jac) -> bool
    { return this->jacobian(x_vec, jac); };

    std::map<NOX::Nln::SolutionType, Teuchos::RCP<Core::LinAlg::Solver>> solver_map;
    solver_map[NOX::Nln::sol_generic] = Teuchos::rcpFromRef(*linear_solver_);

    adapter_.emplace(context.comm, nox_params, solver_map, context.x, context.jacobian,
        std::move(residual_callback), std::move(jacobian_callback));
  }

  unsigned int NewtonSparse::solve(double dt)
  {
    dt_ = dt;
    const unsigned int iterations = adapter_->solve();
    sync_state(system_, x_solution_, dt_);

    return iterations;
  }

  bool NewtonSparse::residual(const Core::LinAlg::Vector<double>& x,
      Core::LinAlg::Vector<double>& residual, NOX::Nln::FillType /*fill_type*/)
  {
    sync_state(system_, x, dt_);
    evaluate_residual(system_, residual, dt_);
    return true;
  }

  bool NewtonSparse::jacobian(
      const Core::LinAlg::Vector<double>& x, Core::LinAlg::SparseOperator& jac)
  {
    // NOX hands back the Jacobian operator passed to the adapter, i.e. our own sparse matrix.
    FOUR_C_ASSERT_ALWAYS(&jac == &jacobian_,
        "ReducedLung::NewtonSparse expects NOX to assemble into the Jacobian given at "
        "construction.");
    sync_state(system_, x, dt_);
    evaluate_linearization(system_, jacobian_target_, dt_);
    return true;
  }

  Teuchos::ParameterList create_nox_parameter_list(const ReducedLungParameters::Dynamics& dynamics)
  {
    Teuchos::ParameterList nox_params;
    nox_params.set("Nonlinear Solver", "Line Search Based");

    auto& pdir = nox_params.sublist("Direction");
    pdir.set("Method", "Newton");
    pdir.sublist("Newton").sublist("Linear Solver");

    nox_params.sublist("Line Search").set("Method", "Full Step");

    auto& outer = nox_params.sublist("Status Test").sublist("Outer Status Test");
    outer.set("Test Type", "Combo");
    outer.set("Combo Type", "OR");

    auto& norm_f = outer.sublist("Test 0");
    norm_f.set("Test Type", "NormF");
    norm_f.set("Quantity Type", "Generic");
    norm_f.set("Tolerance Type", "Absolute");
    norm_f.set<double>("Tolerance", dynamics.nonlinear_residual_tolerance);
    norm_f.set("Norm Type", "Two Norm");
    norm_f.set("Scale Type", "Unscaled");

    auto& max_iters = outer.sublist("Test 1");
    max_iters.set("Test Type", "MaxIters");
    max_iters.set<int>("Maximum Iterations", dynamics.max_nonlinear_iterations);

    return nox_params;
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
