// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_reduced_lung_1d_pipe_flow_input.hpp"

#include "4C_io_input_spec_builders.hpp"

FOUR_C_NAMESPACE_OPEN

namespace
{
  using namespace Core::IO::InputSpecBuilders;
  using Parameters = ReducedLung::PipeFlow1D::Parameters;
  using BoundaryConditions = Parameters::BoundaryConditions;
  using FromFunctionDefinition = BoundaryConditions::FromFunctionDefinition;
  using Outlet = BoundaryConditions::Outlet;
  using RheologicalElasticity = Outlet::RheologicalElasticity;
  using RheologicalModel = RheologicalElasticity::RheologicalModel;
  using ElasticityModel = RheologicalElasticity::ElasticityModel;

  Core::IO::InputSpec dynamics_spec()
  {
    return group<Parameters::Dynamics>("dynamics",
        {
            parameter<double>("time_increment",
                {
                    .description = "Time increment dt.",
                    .validator = Validators::positive<double>(),
                    .store = in_struct(&Parameters::Dynamics::time_increment),
                }),
            parameter<int>("number_of_steps",
                {
                    .description = "Number of time steps.",
                    .validator = Validators::positive_or_zero<int>(),
                    .store = in_struct(&Parameters::Dynamics::number_of_steps),
                }),
            parameter<int>("results_every",
                {
                    .description = "Increment for writing results; 0 writes none.",
                    .default_value = 1,
                    .validator = Validators::positive_or_zero<int>(),
                    .store = in_struct(&Parameters::Dynamics::results_every),
                }),
            parameter<int>("linear_solver",
                {
                    .description = "Number of the linear solver used for the mass matrix.",
                    .store = in_struct(&Parameters::Dynamics::linear_solver),
                }),
        },
        {
            .description = "Time integration of the 1D pipe flow model.",
            .store = in_struct(&Parameters::dynamics),
        });
  }

  Core::IO::InputSpec geometry_spec()
  {
    return group<Parameters::Geometry>("geometry",
        {
            parameter<std::filesystem::path>("file",
                {
                    .description =
                        "Path to the VTU mesh file describing the vessel network. Either absolute "
                        "or relative to the input file. The mesh provides the nodes and the line2 "
                        "cells of the network and is also the source of all input fields that are "
                        "given as `from_mesh`. Such fields are read from the cell data of the "
                        "mesh; point data is not supported.",
                    .store = in_struct(&Parameters::Geometry::file),
                }),
        },
        {
            .description = "Geometry of the vessel network.",
            .store = in_struct(&Parameters::geometry),
        });
  }

  Core::IO::InputSpec fluid_properties_spec()
  {
    return group<Parameters::FluidProperties>("fluid_properties",
        {
            parameter<double>("density",
                {
                    .description = "Density of the fluid.",
                    .validator = Validators::positive<double>(),
                    .store = in_struct(&Parameters::FluidProperties::density),
                }),
            parameter<double>("dynamic_viscosity",
                {
                    .description = "Dynamic viscosity of the fluid.",
                    .validator = Validators::positive<double>(),
                    .store = in_struct(&Parameters::FluidProperties::dynamic_viscosity),
                }),
        },
        {
            .description = "Properties of the fluid in the vessels.",
            .store = in_struct(&Parameters::fluid_properties),
        });
  }

  Core::IO::InputSpec vessels_spec()
  {
    return group<Parameters::Vessels>("vessels",
        {
            input_field<double>("radius",
                {
                    .description = "Reference radius of the vessel.",
                    .store = in_struct(&Parameters::Vessels::radius),
                }),
            input_field<double>("wall_thickness",
                {
                    .description = "Wall thickness of the vessel.",
                    .store = in_struct(&Parameters::Vessels::wall_thickness),
                }),
            input_field<double>("young_modulus",
                {
                    .description = "Young's modulus of the vessel wall.",
                    .store = in_struct(&Parameters::Vessels::young_modulus),
                }),
            parameter<double>("poisson_ratio",
                {
                    .description = "Poisson ratio of the vessel wall.",
                    .validator =
                        Validators::in_range(Validators::excl(-1.0), Validators::excl(1.0)),
                    .store = in_struct(&Parameters::Vessels::wall_poisson_ratio),
                }),
        },
        {
            .description = "Geometry and wall properties of the vessels. Every cell of the "
                           "mesh is a vessel element.",
            .store = in_struct(&Parameters::vessels),
        });
  }

  Core::IO::InputSpec rheological_model_spec()
  {
    return group<RheologicalModel>("rheological_model",
        {
            input_field<RheologicalModel::RheologicalModelType>("rheological_model_type",
                {
                    .description = "Type of the rheological model.",
                    .store = in_struct(&RheologicalModel::rheological_model_type),
                }),
            group<RheologicalModel::KelvinVoigt>("kelvin_voigt",
                {
                    input_field<double>("viscosity_kelvin_voigt_eta",
                        {
                            .description = "Dashpot viscosity of the Kelvin-Voigt body.",
                            .store = in_struct(
                                &RheologicalModel::KelvinVoigt::viscosity_kelvin_voigt_eta),
                        }),
                },
                {
                    .description = "Kelvin-Voigt model of the outlet.",
                    .required = false,
                    .store = in_struct(&RheologicalModel::kelvin_voigt),
                }),
            group<RheologicalModel::FourElementMaxwell>("4_element_maxwell",
                {
                    input_field<double>("viscosity_kelvin_voigt_eta",
                        {
                            .description = "Dashpot viscosity of the Kelvin-Voigt body.",
                            .store = in_struct(
                                &RheologicalModel::FourElementMaxwell::viscosity_kelvin_voigt_eta),
                        }),
                    input_field<double>("viscosity_maxwell_eta_m",
                        {
                            .description = "Dashpot viscosity of the Maxwell body.",
                            .store = in_struct(
                                &RheologicalModel::FourElementMaxwell::viscosity_maxwell_eta_m),
                        }),
                    input_field<double>("elasticity_maxwell_e_m",
                        {
                            .description = "Spring stiffness of the Maxwell body.",
                            .store = in_struct(
                                &RheologicalModel::FourElementMaxwell::elasticity_maxwell_e_m),
                        }),
                },
                {
                    .description = "4-element Maxwell model of the outlet.",
                    .required = false,
                    .store = in_struct(&RheologicalModel::four_element_maxwell),
                }),
        },
        {
            .description = "Rheological model of the outlet.",
            .store = in_struct(&RheologicalElasticity::rheological_model),
        });
  }

  Core::IO::InputSpec elasticity_model_spec()
  {
    return group<ElasticityModel>("elasticity_model",
        {
            input_field<ElasticityModel::ElasticityModelType>("elasticity_model_type",
                {
                    .description = "Type of the elasticity model.",
                    .store = in_struct(&ElasticityModel::elasticity_model_type),
                }),
            group<ElasticityModel::Linear>("linear",
                {
                    input_field<double>("elasticity_e",
                        {
                            .description = "Linear elastic stiffness.",
                            .store = in_struct(&ElasticityModel::Linear::elasticity_e),
                        }),
                },
                {
                    .description = "Linear elastic spring of the outlet.",
                    .required = false,
                    .store = in_struct(&ElasticityModel::linear),
                }),
            group<ElasticityModel::Ogden>("ogden",
                {
                    input_field<double>("ogden_parameter_kappa",
                        {
                            .description = "Parameter kappa of the volumetric Ogden law.",
                            .store = in_struct(&ElasticityModel::Ogden::ogden_parameter_kappa),
                        }),
                    input_field<double>("ogden_parameter_beta",
                        {
                            .description = "Parameter beta of the volumetric Ogden law.",
                            .store = in_struct(&ElasticityModel::Ogden::ogden_parameter_beta),
                        }),
                },
                {
                    .description = "Volumetric Ogden spring of the outlet.",
                    .required = false,
                    .store = in_struct(&ElasticityModel::ogden),
                }),
        },
        {
            .description = "Elasticity model of the outlet.",
            .store = in_struct(&RheologicalElasticity::elasticity_model),
        });
  }

  Core::IO::InputSpec outlet_spec()
  {
    return group<Outlet>("outlet",
        {
            parameter<std::optional<Outlet::Type>>("type",
                {
                    .description = "Outlet model closing every outlet of the vessel network.",
                    .store = in_struct(&Outlet::outlet_type),
                }),
            group<RheologicalElasticity>("rheological_elasticity_model",
                {
                    input_field<double>("v0",
                        {
                            .description = "Reference volume of the outlet at simulation start.",
                            .store = in_struct(&RheologicalElasticity::v0),
                        }),
                    rheological_model_spec(),
                    elasticity_model_spec(),
                },
                {
                    .description = "Rheological-elasticity outlet parameters.",
                    .required = false,
                    .store = in_struct(&Outlet::rheological_elasticity),
                }),
            group<Outlet::Windkessel>("windkessel_model",
                {
                    input_field<double>("proximal_resistance_R_p",
                        {
                            .description = "Proximal resistance of the Windkessel model.",
                            .store = in_struct(&Outlet::Windkessel::proximal_resistance_R_p),
                        }),
                    input_field<double>("compliance_C",
                        {
                            .description = "Compliance of the Windkessel model.",
                            .store = in_struct(&Outlet::Windkessel::compliance_C),
                        }),
                    input_field<double>("distal_resistance_R_d",
                        {
                            .description = "Distal resistance of the Windkessel model.",
                            .store = in_struct(&Outlet::Windkessel::distal_resistance_R_d),
                        }),
                    input_field<double>("pressure_peripheral",
                        {
                            .description = "Peripheral pressure after the Windkessel model.",
                            .store = in_struct(&Outlet::Windkessel::pressure_peripheral),
                        }),
                },
                {
                    .description = "Windkessel outlet parameters.",
                    .required = false,
                    .store = in_struct(&Outlet::windkessel),
                }),
            group<Outlet::StructuredTree>("structured_tree_model",
                {
                    input_field<double>("exponent_xi",
                        {
                            .description = "Power-law exponent in $r_p^{\\xi} = r_{d1}^{\\xi} + "
                                           "r_{d2}^{\\xi}$ (Olufsen: 2.76).",
                            .store = in_struct(&Outlet::StructuredTree::exponent_xi),
                        }),
                    input_field<double>("asymmetry_ratio_gamma",
                        {
                            .description = "$\\gamma = (r_{small} / r_{large})^2$ (Olufsen: 0.41).",
                            .store = in_struct(&Outlet::StructuredTree::asymmetry_ratio_gamma),
                        }),
                    input_field<double>("termination_radius_r_min",
                        {
                            .description = "Minimum radius where the structured tree terminates.",
                            .store = in_struct(&Outlet::StructuredTree::termination_radius_r_min),
                        }),
                    input_field<double>("peripheral_resistance_R_peri",
                        {
                            .description = "Peripheral resistance at the terminal arterioles.",
                            .store =
                                in_struct(&Outlet::StructuredTree::peripheral_resistance_R_peri),
                        }),
                    input_field<int>("stiffness_function_id",
                        {
                            .description = "FUNCT ID defining $Eh/r$ as a VARFUNCTION in $r$.",
                            .store = in_struct(&Outlet::StructuredTree::stiffness_function_id),
                        }),
                    input_field<double>("length_coefficient",
                        {
                            .description = "$k_l$ in $l = k_l \\cdot r^{k_{exp}}$.",
                            .store = in_struct(&Outlet::StructuredTree::length_coefficient),
                        }),
                    input_field<double>("length_exponent",
                        {
                            .description = "$k_{exp}$ in $l = k_l \\cdot r^{k_{exp}}$.",
                            .store = in_struct(&Outlet::StructuredTree::length_exponent),
                        }),
                    parameter<std::optional<double>>("cardiac_period",
                        {
                            .description =
                                "Duration of one cardiac cycle on which the structured tree "
                                "impulse response is built. Defaults to the final time.",
                            .store = in_struct(&Outlet::StructuredTree::cardiac_period),
                        }),
                },
                {
                    .description = "Structured tree outlet parameters.",
                    .required = false,
                    .store = in_struct(&Outlet::structured_tree),
                }),
            group<Outlet::Reflection>("reflection_model",
                {
                    input_field<double>("reflection_factor",
                        {
                            .description =
                                "Reflection coefficient of the outgoing wave (0 is a free "
                                "outflow, values in [-1, 1] are valid).",
                            .store = in_struct(&Outlet::Reflection::reflection_factor),
                        }),
                },
                {
                    .description = "Reflection outlet parameters.",
                    .required = false,
                    .store = in_struct(&Outlet::reflection),
                }),
        },
        {
            .description = "Outlet model closing every outlet of the vessel network. Without it, "
                           "every outlet node needs a 'pressure' or 'flow' boundary condition. "
                           "Parameters given as fields can vary per element.",
            .required = false,
            .store = in_struct(&BoundaryConditions::outlet),
        });
  }

  Core::IO::InputSpec boundary_conditions_spec()
  {
    const Core::IO::InputSpec from_function_definition_spec = all_of({
        parameter<int>("id",
            {
                .description =
                    "Unique positive id of this definition. It is referenced by the `bc_id` point "
                    "data of the mesh: every node with this `bc_id` carries this boundary "
                    "condition. The id 0 marks nodes without a boundary condition and cannot be "
                    "defined.",
                .validator = Validators::positive<int>(),
            }),
        parameter<int>("function_id",
            {
                .description = "Id of the function of time prescribing the boundary value.",
                .validator = Validators::positive<int>(),
            }),
    });

    // Converts a list of function-valued definitions into @p member.
    const auto store_from_function_definitions =
        [](std::vector<FromFunctionDefinition> BoundaryConditions::* member)
    {
      return StoreFunction<Core::IO::InputParameterContainer::List>(
          [member](Storage& storage, Core::IO::InputParameterContainer::List&& value)
          {
            FOUR_C_ASSERT(storage.type() == typeid(BoundaryConditions),
                "Implementation error: expected BoundaryConditions storage.");

            auto& target = std::any_cast<BoundaryConditions&>(storage).*member;
            // The store also runs from set_default_value(), so it may see the same target twice.
            target.clear();
            for (const auto& entry : value)
            {
              target.push_back(FromFunctionDefinition{
                  .id = entry.get<int>("id"), .function_id = entry.get<int>("function_id")});
            }

            return StoreStatus::ok();
          },
          typeid(BoundaryConditions));
    };

    return group<BoundaryConditions>("boundary_conditions",
        {
            list("pressure", from_function_definition_spec,
                {
                    .description = "Reusable pressure boundary condition definitions.",
                    .required = false,
                    .store = store_from_function_definitions(&BoundaryConditions::pressure),
                }),
            list("flow", from_function_definition_spec,
                {
                    .description = "Reusable volumetric flow boundary condition definitions.",
                    .required = false,
                    .store = store_from_function_definitions(&BoundaryConditions::flow),
                }),
            outlet_spec(),
        },
        {
            .description = "Boundary conditions of the vessel network.",
            .store = in_struct(&Parameters::boundary_conditions),
        });
  }
}  // namespace

Core::IO::InputSpec ReducedLung::PipeFlow1D::valid_parameters()
{
  return group<Parameters>("reduced_lung_1d_pipe_flow",
      {
          dynamics_spec(),
          geometry_spec(),
          fluid_properties_spec(),
          vessels_spec(),
          boundary_conditions_spec(),
      },
      {
          .description = "1D pipe flow model of a vessel network.",
          .required = false,
      });
}

FOUR_C_NAMESPACE_CLOSE
