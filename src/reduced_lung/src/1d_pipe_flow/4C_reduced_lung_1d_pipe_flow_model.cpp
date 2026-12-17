// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_model.hpp"

#include "4C_fem_discretization.hpp"
#include "4C_io_discretization_visualization_writer_mesh.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linear_solver_method_linalg.hpp"
#include "4C_reduced_lung_1d_pipe_flow_mesh.hpp"
#include "4C_reduced_lung_1d_pipe_flow_output.hpp"
#include "4C_reduced_lung_1d_pipe_flow_resulttest.hpp"
#include "4C_reduced_lung_1d_pipe_flow_system.hpp"
#include "4C_reduced_lung_mesh.hpp"

#include <Teuchos_ParameterList.hpp>
#include <Teuchos_TimeMonitor.hpp>

#include <cmath>
#include <memory>
#include <optional>
#include <utility>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  /**
   * Owns setup, state, and solver of one 1D pipe flow model.
   */
  struct Model::Impl
  {
    explicit Impl(ModelContext context)
        : context_(std::move(context)),
          discretization_(build_discretization_from_vtu(context_.comm,
              context_.parameters.geometry.file, context_.rebalance_parameters, lung_mesh_)),
          system_(build_system(*discretization_, context_.parameters, lung_mesh_.bc_nodes,
              context_.function_manager)),
          trial_solution_(*discretization_->dof_row_map()),
          mass_matrix_(
              std::make_shared<Core::LinAlg::SparseMatrix>(*discretization_->dof_row_map(), 4)),
          rhs_(std::make_shared<Core::LinAlg::Vector<double>>(*discretization_->dof_row_map())),
          y_(std::make_shared<Core::LinAlg::Vector<double>>(*discretization_->dof_row_map())),
          visualization_writer_(
              discretization_, Core::IO::visualization_parameters_factory(
                                   context_.io_parameters.sublist("RUNTIME VTK OUTPUT"),
                                   *context_.output_control_file, 0.0)),
          solver_(context_.linear_solver_parameters, comm(), context_.solver_params_callback,
              context_.verbosity)
    {
    }

    [[nodiscard]] MPI_Comm comm() const { return discretization_->get_comm(); }

    void solve_step(const double dt)
    {
      FOUR_C_ASSERT_ALWAYS(dt > 0.0, "1D pipe flow step size must be positive, got {}.", dt);
      check_step_size_of_structured_tree(dt);

      evaluate_step(system_, *discretization_, mass_matrix_, rhs_, accepted_time_, dt);

      mass_matrix_->epetra_matrix().FillComplete();

      solver_.hard_reset();
      // y = M^-1 * rhs
      [[maybe_unused]] int error = solver_.solve(mass_matrix_, y_, rhs_, {});
      FOUR_C_ASSERT(error == 0, "Error Code {}: solver solve failed.", error);

      mass_matrix_->zero();

      // U_n+1 = 1.0 * U_n + dt*y
      trial_solution_.update(1.0, *system_.solution, 0.0);
      trial_solution_.update(dt, y_->as_multi_vector(), 1.0);

      // reset used vectors
      rhs_->put_scalar(0.0);
      y_->put_scalar(0.0);

      trial_dt_ = dt;
    }

    /**
     * Take over the last trial solution and advance the history of the outlet models with it.
     */
    void accept_step()
    {
      FOUR_C_ASSERT_ALWAYS(trial_dt_.has_value(),
          "1D pipe flow accept_step() requires a solve_step() since the last accepted step.");

      PipeFlow1D::accept_step(system_, trial_solution_, *trial_dt_);

      accepted_time_ += *trial_dt_;
      trial_dt_.reset();
    }

    /**
     * The impulse response of a structured tree is sampled with the time increment of the input, so
     * its convolution with the flow history is only valid for this step size.
     */
    void check_step_size_of_structured_tree(const double dt) const
    {
      using OutletType = Parameters::BoundaryConditions::Outlet::Type;
      if (context_.parameters.boundary_conditions.outlet.outlet_type != OutletType::StructuredTree)
        return;

      const double time_increment = context_.parameters.dynamics.time_increment;
      FOUR_C_ASSERT_ALWAYS(std::abs(dt - time_increment) <= 1e-10 * time_increment,
          "Structured tree outlets require the constant step size {} of the input, got {}.",
          time_increment, dt);
    }

    void write_output(const int step)
    {
      TEUCHOS_FUNC_TIME_MONITOR("Write output");
      collect_runtime_output_data(visualization_writer_, *discretization_, *system_.solution,
          *system_.beta, *system_.reference_area_0, accepted_time_);
      visualization_writer_.write_to_disk(accepted_time_, step);
    }

    const ModelContext context_;

    // geometry read from VTU mesh: the pipe cells form the discretization, boundary conditions
    // are assigned to its nodes via their `bc_id`
    LungMesh lung_mesh_;
    std::shared_ptr<Core::FE::Discretization> discretization_;

    //! Equations and accepted state of the network.
    System system_;
    double accepted_time_ = 0.0;

    // trial state of the last solve_step()
    Core::LinAlg::Vector<double> trial_solution_;
    //! Step size of the last solve_step(), empty if there is no trial state to accept.
    std::optional<double> trial_dt_;

    // linear system
    std::shared_ptr<Core::LinAlg::SparseMatrix> mass_matrix_;
    std::shared_ptr<Core::LinAlg::Vector<double>> rhs_;
    std::shared_ptr<Core::LinAlg::Vector<double>> y_;

    Core::IO::DiscretizationVisualizationWriterMesh visualization_writer_;
    Core::LinAlg::Solver solver_;
  };

  Model::Model(ModelContext context) : pimpl_(std::make_unique<Impl>(std::move(context))) {}

  Model::~Model() = default;

  void Model::solve_step(const double dt) { pimpl_->solve_step(dt); }

  void Model::accept_step() { pimpl_->accept_step(); }

  double Model::time() const { return pimpl_->accepted_time_; }

  void Model::write_output(const int step) const { pimpl_->write_output(step); }

  std::shared_ptr<Core::Utils::ResultTest> Model::create_result_test() const
  {
    return std::make_shared<ResultTest>(pimpl_->discretization_,
        std::make_shared<const Core::LinAlg::Vector<double>>(*pimpl_->system_.solution),
        pimpl_->system_.all_outlets, pimpl_->system_.outlet_model_index_by_global_nid);
  }
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE
