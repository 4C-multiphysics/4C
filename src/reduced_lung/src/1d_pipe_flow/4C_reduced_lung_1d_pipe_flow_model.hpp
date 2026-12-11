// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_MODEL_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_MODEL_HPP

#include "4C_config.hpp"

#include "4C_io_pstream.hpp"
#include "4C_rebalance.hpp"
#include "4C_reduced_lung_1d_pipe_flow_input.hpp"

#include <mpi.h>

#include <functional>
#include <memory>

namespace Teuchos
{
  class ParameterList;
}

FOUR_C_NAMESPACE_OPEN

namespace Core::IO
{
  class OutputControl;
}

namespace Core::Utils
{
  class FunctionOfAnything;
  class FunctionOfTime;
  class ResultTest;
}  // namespace Core::Utils

namespace ReducedLung::PipeFlow1D
{
  /**
   * @brief Everything a 1D pipe flow model needs, passed in explicitly.
   *
   * The model does not read from Global::Problem. It keeps using the referenced parameter lists and
   * the functions returned by the callbacks after construction, so they must outlive it.
   */
  struct ModelContext
  {
    Parameters parameters;
    MPI_Comm comm;
    Core::Rebalance::RebalanceParameters rebalance_parameters;
    const Teuchos::ParameterList& io_parameters;
    const Teuchos::ParameterList& linear_solver_parameters;
    std::function<const Teuchos::ParameterList&(int)> solver_params_callback;
    Core::IO::Verbositylevel verbosity;
    std::shared_ptr<Core::IO::OutputControl> output_control_file;
    std::function<const Core::Utils::FunctionOfTime&(int)> function_of_time_by_id;
    std::function<const Core::Utils::FunctionOfAnything&(int)> function_of_anything_by_id;
  };

  /**
   * @brief One 1D pipe flow network with its time integration, driven step by step from outside.
   *
   * Calculate flow velocity and vessel area as primary variables in a pipe over time. Pressure
   * and flux can be determined from these two variables. For calculation, the governing
   * equations are solved on each element and then assembled for the whole geometry. (I) : (par
   * A / par t) + (par (A * u) / par x) = 0 (II) : (par u / par t) + 1/rho (par p / par x) +
   * viscosity * u / A = 0
   *
   * A time step is split into a trial solve and an explicit acceptance:
   *
   *   model.solve_step(dt);  // may be repeated, e.g. in coupling iterations
   *   model.accept_step();   // accept the last trial solution
   *
   * solve_step() always starts from the last accepted state and leaves it untouched, so calling
   * it repeatedly within one time step needs no state save or restore. Only accept_step() advances
   * the history of the outlet models.
   */
  class Model
  {
   public:
    /**
     * @brief Build the discretization, junctions, and outlets, and set the initial state.
     */
    explicit Model(const ModelContext& context);

    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = delete;
    Model& operator=(Model&&) = delete;

    /**
     * @brief Solve for the state at time() + @p dt, starting from the last accepted state.
     *
     * @param dt Step size from the last accepted state. Structured tree outlets require the
     * `time_increment` of the parameters, since their impulse response is sampled with it.
     */
    void solve_step(double dt);

    /**
     * @brief Make the last trial solution the new accepted state and advance time().
     */
    void accept_step();

    /**
     * @brief Time of the last accepted state.
     */
    [[nodiscard]] double time() const;

    /**
     * @brief Write visualization output of the accepted state.
     */
    void write_output(int step) const;

    /**
     * @brief Create a result test that checks a copy of the accepted state.
     */
    [[nodiscard]] std::shared_ptr<Core::Utils::ResultTest> create_result_test() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
  };
}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
