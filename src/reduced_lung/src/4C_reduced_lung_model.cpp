// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_model.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_io.hpp"
#include "4C_io_discretization_visualization_writer_mesh.hpp"
#include "4C_linalg_map.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_reduced_lung_airways.hpp"
#include "4C_reduced_lung_boundary_conditions.hpp"
#include "4C_reduced_lung_junctions.hpp"
#include "4C_reduced_lung_mesh.hpp"
#include "4C_reduced_lung_newton_sparse.hpp"
#include "4C_reduced_lung_newton_tree.hpp"
#include "4C_reduced_lung_output.hpp"
#include "4C_reduced_lung_restart.hpp"
#include "4C_reduced_lung_resulttest.hpp"
#include "4C_reduced_lung_system.hpp"
#include "4C_reduced_lung_terminal_unit.hpp"
#include "4C_reduced_lung_tree_linear_solver.hpp"
#include "4C_reduced_lung_tree_metadata.hpp"
#include "4C_utils_exceptions.hpp"

#include <Teuchos_TimeMonitor.hpp>

#include <memory>
#include <optional>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung
{
  /**
   * Owns setup, state, and solver of one reduced-lung model.
   */
  struct Model::Impl
  {
    explicit Impl(ModelContext context)
        : context_(std::move(context)),
          discretization_(
              std::make_shared<Core::FE::Discretization>("reduced_lung", context_.comm, 3))
    {
      build_discretization();
      system_ = build_system(*discretization_, context_.parameters, element_types_,
          lung_mesh_.bc_nodes, context_.function_manager);
      print_instantiated_object_counts(system_, comm());
      // The wall equation only sees the change of the external pressure over a step, so the
      // history starts from the inputs at the initial time.
      prepare_step(system_, accepted_time_, comm());
      Airways::accept_step_inputs(system_.airways);
      x_ = std::make_unique<Core::LinAlg::Vector<double>>(*system_.row_map, true);
      build_nonlinear_solver();
    }

    [[nodiscard]] MPI_Comm comm() const { return discretization_->get_comm(); }

    unsigned int solve_step(double dt)
    {
      FOUR_C_ASSERT_ALWAYS(dt > 0.0, "Reduced lung step size must be positive, got {}.", dt);

      prepare_step(system_, accepted_time_ + dt, comm());
      const unsigned int iterations = nonlinear_solver_->solve(dt);

      trial_dt_ = dt;
      return iterations;
    }

    /**
     * Advance the airway and terminal-unit history with the last trial solution.
     */
    void accept_step()
    {
      FOUR_C_ASSERT_ALWAYS(trial_dt_.has_value(),
          "Reduced lung accept_step() requires a solve_step() since the last accepted step.");

      ReducedLung::accept_step(system_, *trial_dt_);
      accepted_time_ += *trial_dt_;
      trial_dt_.reset();
    }

    [[nodiscard]] Restart::State restart_state()
    {
      return Restart::State{.discretization = *discretization_,
          .airways = system_.airways,
          .terminal_units = system_.terminal_units,
          .element_dofs = system_.element_dofs,
          .locally_relevant_dofs = *system_.locally_relevant_dofs,
          .x = *x_};
    }

    void write_restart(int step)
    {
      FOUR_C_ASSERT_ALWAYS(!trial_dt_.has_value(),
          "Reduced lung write_restart() requires the trial solution to be accepted first.");

      if (restart_writer_ == nullptr)
      {
        restart_writer_ = std::make_unique<Core::IO::DiscretizationWriter>(*discretization_,
            *context_.output_control_file, Core::FE::ShapeFunctionType::polynomial);
      }
      restart_writer_->new_step(step, accepted_time_);
      Restart::write(*restart_writer_, restart_state());
    }

    void read_restart(int step)
    {
      FOUR_C_ASSERT_ALWAYS(context_.input_control_file != nullptr,
          "Reduced lung read_restart() requires the input control file in the model context.");

      Core::IO::DiscretizationReader reader(*discretization_, context_.input_control_file, step);
      Restart::State state = restart_state();
      Restart::read(reader, state);
      accepted_time_ = reader.read_double("time");
      trial_dt_.reset();

      // The visualization output continues the time series of the restarted run.
      build_visualization_writer(accepted_time_);
    }

    void build_visualization_writer(double restart_time)
    {
      visualization_writer_ = std::make_unique<Core::IO::DiscretizationVisualizationWriterMesh>(
          discretization_, Core::IO::visualization_parameters_factory(
                               context_.io_parameters.sublist("RUNTIME VTK OUTPUT"),
                               *context_.output_control_file, restart_time));
    }

    void write_output(int step) const
    {
      FOUR_C_ASSERT_ALWAYS(!trial_dt_.has_value(),
          "Reduced lung write_output() requires the trial solution to be accepted first.");

      visualization_writer_->reset();
      collect_runtime_output_data(*visualization_writer_, system_.airways, system_.terminal_units,
          *system_.locally_relevant_dofs, *discretization_->element_row_map(),
          context_.parameters.dynamics.output_verbosity);
      visualization_writer_->write_to_disk(accepted_time_, step);
    }

    /**
     * Build the local reduced-lung discretization and visualization writer.
     */
    void build_discretization()
    {
      lung_mesh_ = build_discretization_from_mesh(
          *discretization_, context_.parameters.geometry.file, context_.rebalance_parameters);
      element_types_ = create_element_types(lung_mesh_.blocks, context_.parameters.lung_tree);

      // Must happen before fill_complete(), which triggers the redistribution of the fields.
      resolve_mesh_data_fields(*discretization_, lung_mesh_.mesh);
      // The input fields have copied out what they need, so rank 0 can drop the mesh. Only the
      // small replicated parts of lung_mesh_ are used from here on.
      lung_mesh_.mesh = {};

      discretization_->fill_complete();

      build_visualization_writer(0.0);
    }

    void build_nonlinear_solver()
    {
      switch (context_.parameters.dynamics.nonlinear_solver)
      {
        case ReducedLungParameters::NonlinearSolverType::NewtonSparse:
          build_newton_sparse_solver();
          break;
        case ReducedLungParameters::NonlinearSolverType::NewtonTree:
          build_newton_tree_solver();
          break;
        default:
          FOUR_C_THROW("Unknown reduced-lung nonlinear solver workflow.");
      }
    }

    /**
     * Build the NewtonSparse driver with an assembled sparse Jacobian.
     */
    void build_newton_sparse_solver()
    {
      sysmat_ = std::make_unique<Core::LinAlg::SparseMatrix>(
          *system_.row_map, *system_.locally_relevant_dof_map, 4);

      nonlinear_solver_ = std::make_unique<NewtonSparse>(NewtonSparseContext{
          .comm = comm(),
          .dynamics = context_.parameters.dynamics,
          .linear_solver_parameters = context_.linear_solver_parameters,
          .solver_params_callback = context_.solver_params_callback,
          .system = system_,
          .x = *x_,
          .jacobian = *sysmat_,
      });
    }

    /**
     * Build the NewtonTree driver with the serial structured-tree linear solver.
     */
    void build_newton_tree_solver()
    {
      TEUCHOS_FUNC_TIME_MONITOR("ReducedLung::NewtonTree: 0) setup");
      const int comm_size = Core::Communication::num_mpi_ranks(comm());
      if (comm_size != 1)
      {
        FOUR_C_THROW(
            "Reduced lung NewtonTree is serial-only, but the run uses {} MPI ranks. Run "
            "NewtonTree with one MPI rank, or select nonlinear_solver: NewtonSparse for MPI "
            "runs.",
            comm_size);
      }

      tree_metadata_ = build_reduced_lung_tree_metadata(ReducedLungTreeMetadataContext{
          .discretization = *discretization_,
          .element_types = element_types_,
          .airways = system_.airways,
          .terminal_units = system_.terminal_units,
          .connections = system_.connections,
          .bifurcations = system_.bifurcations,
          .boundary_conditions = system_.boundary_conditions,
          .row_map = *system_.row_map,
          .locally_relevant_dof_map = *system_.locally_relevant_dof_map,
      });
      tree_linear_solver_ = std::make_shared<TreeLinearSolver>(
          TreeLinearSolverContext{.tree_metadata = *tree_metadata_});

      nonlinear_solver_ = std::make_unique<NewtonTree>(NewtonTreeContext{
          .comm = comm(),
          .dynamics = context_.parameters.dynamics,
          .tree_linear_solver = tree_linear_solver_,
          .system = system_,
          .x = *x_,
      });
    }

    const ModelContext context_;
    std::shared_ptr<Core::FE::Discretization> discretization_;
    std::unique_ptr<Core::IO::DiscretizationVisualizationWriterMesh> visualization_writer_;
    //! Created on the first write_restart(), so runs without restart output open no result files.
    std::unique_ptr<Core::IO::DiscretizationWriter> restart_writer_;

    LungMesh lung_mesh_;
    std::vector<ReducedLungParameters::LungTree::ElementType> element_types_;
    System system_;
    //! Owned dofs, the solution vector of the nonlinear solver.
    std::unique_ptr<Core::LinAlg::Vector<double>> x_;

    std::unique_ptr<Core::LinAlg::SparseMatrix> sysmat_;
    std::optional<ReducedLungTreeMetadata> tree_metadata_;
    std::shared_ptr<TreeLinearSolver> tree_linear_solver_;
    std::unique_ptr<NonlinearSolver> nonlinear_solver_;

    double accepted_time_ = 0.0;
    //! Step size of the last solve_step(), reset by accept_step().
    std::optional<double> trial_dt_;
  };

  Model::Model(ModelContext context) : pimpl_(std::make_unique<Impl>(std::move(context))) {}

  Model::~Model() = default;

  unsigned int Model::solve_step(double dt) { return pimpl_->solve_step(dt); }

  void Model::accept_step() { pimpl_->accept_step(); }

  double Model::time() const { return pimpl_->accepted_time_; }

  void Model::write_output(int step) const { pimpl_->write_output(step); }

  void Model::write_restart(int step) { pimpl_->write_restart(step); }

  void Model::read_restart(int step) { pimpl_->read_restart(step); }

  std::shared_ptr<Core::Utils::ResultTest> Model::create_result_test() const
  {
    return std::make_shared<ResultTest>(pimpl_->system_.airways, pimpl_->system_.terminal_units,
        *pimpl_->system_.locally_relevant_dofs);
  }
}  // namespace ReducedLung

FOUR_C_NAMESPACE_CLOSE
