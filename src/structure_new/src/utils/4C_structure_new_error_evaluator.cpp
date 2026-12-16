// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_structure_new_error_evaluator.hpp"

#include "4C_comm_mpi_utils.hpp"
#include "4C_global_data.hpp"
#include "4C_io_control.hpp"
#include "4C_io_yaml.hpp"
#include "4C_structure_new_model_evaluator_data.hpp"

FOUR_C_NAMESPACE_OPEN

Solid::ErrorEvaluator::Parameters Solid::ErrorEvaluator::error_evaluator_parameter_factory(
    const Teuchos::ParameterList& parameter_list)
{
  Solid::ErrorEvaluator::Parameters parameters;

  parameters.evaluate_error_analytical =
      parameter_list.get<bool>("EVALUATE_ERROR_ANALYTICAL_REFERENCE");
  parameters.evaluate_error_analytical_displacement_function_id =
      parameter_list.get<int>("ANALYTICAL_DISPLACEMENT_FUNCTION");
  parameters.evaluate_error_analytical_lagrange_multiplier_function_id =
      parameter_list.get<int>("ANALYTICAL_MESHTYING_LAGRANGE_MULTIPLIER_FUNCTION");

  return parameters;
}


void Solid::ErrorEvaluator::write_error(
    const Results& results, Core::FE::Discretization& discretization)
{
  if (Core::Communication::my_mpi_rank(discretization.get_comm()) != 0) return;

  auto tree = Core::IO::init_yaml_tree_with_exceptions();
  auto root = tree.rootref();
  root.set_map();

  const auto write_scalar = [&](ryml::csubstr key, double value)
  { Core::IO::emit_value_as_yaml(Core::IO::YamlNodeRef{root[key], {}}, value); };

  if (results.number_of_degrees_of_freedom)
    write_scalar("number_of_dofs", *results.number_of_degrees_of_freedom);

  if (results.integrated_volume) write_scalar("reference_volume", *results.integrated_volume);

  if (results.integrated_squared_displacements)
    write_scalar("displacement_integral", *results.integrated_squared_displacements);

  if (results.integrated_squared_error_displacements)
    write_scalar(
        "displacement_error_l2_norm", std::sqrt(*results.integrated_squared_error_displacements));

  if (results.integrated_squared_gradient_error_displacements)
    write_scalar("displacement_error_h1_semi_norm",
        std::sqrt(*results.integrated_squared_gradient_error_displacements));

  if (results.number_of_degrees_of_freedom_lagrange_multiplier)
    write_scalar("number_of_dofs_lagrange_multiplier",
        *results.number_of_degrees_of_freedom_lagrange_multiplier);

  if (results.integrated_squared_error_lagrange_multipliers)
    write_scalar("lagrange_multiplier_error_l2_norm",
        std::sqrt(*results.integrated_squared_error_lagrange_multipliers));

  const std::string filename = Global::Problem::instance()->output_control_file()->file_name() +
                               "-error_evaluation_analytical_reference.yaml";

  std::ofstream output(filename);
  if (!output) FOUR_C_THROW("Could not open '{}' for writing.", filename);

  output << tree;
  output.close();
  if (!output) FOUR_C_THROW("Could not write '{}'.", filename);
}

FOUR_C_NAMESPACE_CLOSE
