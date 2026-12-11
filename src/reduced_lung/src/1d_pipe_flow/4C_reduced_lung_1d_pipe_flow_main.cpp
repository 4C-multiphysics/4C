// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_main.hpp"

#include "4C_comm_utils.hpp"
#include "4C_geometric_search_input.hpp"
#include "4C_global_data.hpp"
#include "4C_rebalance.hpp"
#include "4C_reduced_lung_1d_pipe_flow_input.hpp"
#include "4C_reduced_lung_1d_pipe_flow_model.hpp"
#include "4C_utils_function.hpp"
#include "4C_utils_function_of_time.hpp"

#include <Teuchos_StandardParameterEntryValidators.hpp>
#include <Teuchos_TimeMonitor.hpp>

FOUR_C_NAMESPACE_OPEN
namespace ReducedLung::PipeFlow1D
{
  namespace
  {
    /**
     * Collect 1D pipe flow input, communicator, IO, and solver configuration from the 4C problem.
     */
    ModelContext make_model_context_from_problem(Global::Problem& problem)
    {
      const auto parameters = problem.parameters().get<Parameters>("reduced_lung_1d_pipe_flow");

      return ModelContext{
          .parameters = parameters,
          .comm = problem.get_communicators().local_comm(),
          .rebalance_parameters =
              Core::Rebalance::RebalanceParameters{
                  .mesh_partitioning_parameters =
                      problem.parameters().get<Core::Rebalance::MeshPartitioningParameters>(
                          "MESH PARTITIONING"),
                  .geometric_search_parameters =
                      Core::GeometricSearch::geometric_search_params_factory(problem.parameters())},
          .io_parameters = problem.io_params(),
          .linear_solver_parameters = problem.solver_params(parameters.dynamics.linear_solver),
          .solver_params_callback = problem.solver_params_callback(),
          .verbosity =
              Teuchos::getIntegralValue<Core::IO::Verbositylevel>(problem.io_params(), "VERBOSITY"),
          .output_control_file = problem.output_control_file(),
          .function_of_time_by_id = [&problem](
                                        int function_id) -> const Core::Utils::FunctionOfTime&
          {
            return problem.function_manager().function_by_id<Core::Utils::FunctionOfTime>(
                function_id);
          },
          .function_of_anything_by_id =
              [&problem](int function_id) -> const Core::Utils::FunctionOfAnything&
          { return problem.function_by_id<Core::Utils::FunctionOfAnything>(function_id); },
      };
    }
  }  // namespace

  void pipe_flow_1d_main()
  {
    Global::Problem& problem = *Global::Problem::instance();
    const ModelContext context = make_model_context_from_problem(problem);
    const auto& dynamics = context.parameters.dynamics;

    Model model(context);
    model.write_output(0);

    for (int step = 1; step <= dynamics.number_of_steps; ++step)
    {
      model.solve_step(dynamics.time_increment);
      model.accept_step();

      if (dynamics.results_every > 0 && step % dynamics.results_every == 0)
      {
        model.write_output(step);
      }
    }
    Teuchos::TimeMonitor::summarize();

    problem.add_field_test(model.create_result_test());
    problem.test_all(context.comm);
  }
}  // namespace ReducedLung::PipeFlow1D
FOUR_C_NAMESPACE_CLOSE
