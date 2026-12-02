// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_INPUT_HPP
#define FOUR_C_REDUCED_LUNG_1D_PIPE_FLOW_INPUT_HPP

#include "4C_config.hpp"

#include "4C_io_input_field.hpp"
#include "4C_io_input_spec.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

FOUR_C_NAMESPACE_OPEN

namespace ReducedLung::PipeFlow1D
{
  /**
   * @brief Input of the 1D pipe flow model, read from the section `reduced_lung_1d_pipe_flow`.
   */
  struct Parameters
  {
    struct Dynamics
    {
      double time_increment;
      int number_of_steps;
      int results_every;
      int linear_solver;
    } dynamics;

    /**
     * The geometry of the vessel network is read from a VTU mesh file. The mesh provides the
     * nodes and the line2 cells of the network, and it is also the source of all input fields
     * that are specified as `from_mesh` in the input file.
     */
    struct Geometry
    {
      std::filesystem::path file;
    } geometry;

    struct FluidProperties
    {
      double density;
      double dynamic_viscosity;
    } fluid_properties;

    /// Geometry and wall properties of the vessels, i.e. of all cells of the mesh. The fields may
    /// vary per element.
    struct Vessels
    {
      Core::IO::InputField<double> radius;
      Core::IO::InputField<double> wall_thickness;
      Core::IO::InputField<double> young_modulus;
      double wall_poisson_ratio;
    } vessels;

    /**
     * Boundary conditions are attached to the nodes of the mesh via its `bc_id` point data
     * array: a node with `bc_id == 0` is unconstrained, a node with `bc_id == N` carries the
     * condition defined below under `id: N`.
     */
    struct BoundaryConditions
    {
      /**
       * One reusable boundary condition whose value follows a function of time. The variable it
       * constrains follows from the list the definition sits in. Any number of nodes may carry
       * the same id.
       */
      struct FromFunctionDefinition
      {
        int id;
        int function_id;
      };

      std::vector<FromFunctionDefinition> pressure;
      std::vector<FromFunctionDefinition> flow;

      /// The outlet model closes every outlet of the network. Its parameters may vary per element.
      struct Outlet
      {
        enum class Type : std::uint8_t
        {
          RheologicalElasticity,
          Windkessel,
          StructuredTree,
          Reflection
        };
        std::optional<Type> outlet_type{};

        struct RheologicalElasticity
        {
          /// Reference volume of the outlet at simulation start.
          Core::IO::InputField<double> v0;

          struct RheologicalModel
          {
            enum class RheologicalModelType : std::uint8_t
            {
              KelvinVoigt,
              FourElementMaxwell,
            };

            Core::IO::InputField<RheologicalModelType> rheological_model_type;

            struct KelvinVoigt
            {
              Core::IO::InputField<double> viscosity_kelvin_voigt_eta;
            } kelvin_voigt;

            struct FourElementMaxwell
            {
              Core::IO::InputField<double> viscosity_kelvin_voigt_eta;
              Core::IO::InputField<double> viscosity_maxwell_eta_m;
              Core::IO::InputField<double> elasticity_maxwell_e_m;
            } four_element_maxwell;
          } rheological_model;

          struct ElasticityModel
          {
            enum class ElasticityModelType : std::uint8_t
            {
              Linear,
              Ogden
            };

            Core::IO::InputField<ElasticityModelType> elasticity_model_type;

            struct Linear
            {
              Core::IO::InputField<double> elasticity_e;
            } linear;

            struct Ogden
            {
              Core::IO::InputField<double> ogden_parameter_kappa;
              Core::IO::InputField<double> ogden_parameter_beta;
            } ogden;
          } elasticity_model;
        } rheological_elasticity;

        struct Windkessel
        {
          Core::IO::InputField<double> proximal_resistance_R_p;
          Core::IO::InputField<double> compliance_C;
          Core::IO::InputField<double> distal_resistance_R_d;
          Core::IO::InputField<double> pressure_peripheral;
        } windkessel;

        struct StructuredTree
        {
          Core::IO::InputField<double> exponent_xi;
          Core::IO::InputField<double> asymmetry_ratio_gamma;
          Core::IO::InputField<double> termination_radius_r_min;
          Core::IO::InputField<double> peripheral_resistance_R_peri;
          Core::IO::InputField<int> stiffness_function_id;
          Core::IO::InputField<double> length_coefficient;
          Core::IO::InputField<double> length_exponent;
          std::optional<double> cardiac_period;
        } structured_tree;

        struct Reflection
        {
          Core::IO::InputField<double> reflection_factor;
        } reflection;
      } outlet;
    } boundary_conditions;
  };
  Core::IO::InputSpec valid_parameters();

}  // namespace ReducedLung::PipeFlow1D

FOUR_C_NAMESPACE_CLOSE

#endif
