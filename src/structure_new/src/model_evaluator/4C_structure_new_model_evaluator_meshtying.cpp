// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_structure_new_model_evaluator_meshtying.hpp"

#include "4C_contact_meshtying_abstract_strategy.hpp"
#include "4C_contact_meshtying_noxinterface.hpp"
#include "4C_contact_meshtying_strategy_factory.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_global_data.hpp"
#include "4C_io.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_utils_densematrix_communication.hpp"
#include "4C_linalg_utils_sparse_algebra_assemble.hpp"
#include "4C_linalg_utils_sparse_algebra_create.hpp"
#include "4C_linalg_utils_sparse_algebra_manipulation.hpp"
#include "4C_linalg_utils_sparse_algebra_math.hpp"
#include "4C_linalg_vector.hpp"
#include "4C_solver_nonlin_nox_group.hpp"
#include "4C_solver_nonlin_nox_group_prepostoperator.hpp"
#include "4C_solver_nonlin_nox_solver_linesearchbased.hpp"
#include "4C_structure_new_dbc.hpp"
#include "4C_structure_new_error_evaluator.hpp"
#include "4C_structure_new_impl_generic.hpp"
#include "4C_structure_new_model_evaluator_data.hpp"
#include "4C_structure_new_model_evaluator_manager.hpp"
#include "4C_structure_new_timint_base.hpp"
#include "4C_utils_exceptions.hpp"

FOUR_C_NAMESPACE_OPEN

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
Solid::ModelEvaluator::Meshtying::Meshtying() : strategy_ptr_(nullptr)
{
  // empty
}


/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::init(
    const std::shared_ptr<Solid::ModelEvaluator::Data>& eval_data_ptr,
    const std::shared_ptr<Solid::TimeInt::BaseDataGlobalState>& gstate_ptr,
    const std::shared_ptr<Solid::TimeInt::BaseDataIO>& gio_ptr,
    const std::shared_ptr<Solid::Integrator>& int_ptr,
    const std::shared_ptr<const Solid::TimeInt::Base>& timint_ptr, const int& dof_offset)
{
  Solid::ModelEvaluator::Generic::init(
      eval_data_ptr, gstate_ptr, gio_ptr, int_ptr, timint_ptr, dof_offset);
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::setup()
{
  check_init();

  // create the meshtying factory
  Mortar::STRATEGY::FactoryMT factory;
  factory.init(global_state_ptr()->get_discret());
  factory.setup(Global::Problem::instance()->n_dim());

  // check the problem dimension
  factory.check_dimension();

  // create some local variables (later to be stored in strategy)
  std::vector<std::shared_ptr<Mortar::Interface>> interfaces;
  Teuchos::ParameterList cparams;

  // read and check contact input parameters
  factory.read_and_check_input(cparams);

  // check for fill_complete of discretization
  if (not discret().filled()) FOUR_C_THROW("discretization is not fill_complete.");

  // ---------------------------------------------------------------------
  // build the meshtying interfaces
  // ---------------------------------------------------------------------
  // FixMe Would be great, if we get rid of these poro parameters...
  bool poro_source = false;
  bool poro_target = false;
  factory.build_interfaces(cparams, interfaces, poro_source, poro_target);

  // ---------------------------------------------------------------------
  // build the solver strategy object
  // ---------------------------------------------------------------------
  strategy_ptr_ =
      factory.build_strategy(cparams, poro_source, poro_target, dof_offset(), interfaces);

  // ---------------------------------------------------------------------
  // final touches to the meshtying strategy
  // ---------------------------------------------------------------------
  strategy_ptr_->store_dirichlet_status(integrator().get_dbc().get_dbc_map_extractor());
  strategy_ptr_->set_state(Mortar::state_new_displacement, integrator().get_dbc().get_zeros());
  strategy_ptr_->save_reference_state(integrator().get_dbc().get_zeros_ptr());
  strategy_ptr_->evaluate_reference_state(global_state().get_delta_time()[0]);
  strategy_ptr_->inttime_init();
  set_time_integration_info(*strategy_ptr_);
  strategy_ptr_->redistribute_meshtying();
  strategy_ptr_->mortar_coupling(integrator().get_dbc().get_zeros_ptr());

  strategy_ptr_->nox_interface_ptr()->init(global_state_ptr());
  strategy_ptr_->nox_interface_ptr()->setup();

  if (!global_state().get_restart_step())
  {
    // perform mesh initialization if required by input parameter MESH_RELOCATION
    auto mesh_relocation_parameter = Teuchos::getIntegralValue<Mortar::MeshRelocation>(
        Global::Problem::instance()->mortar_coupling_params(), "MESH_RELOCATION");

    if (mesh_relocation_parameter == Mortar::relocation_initial)
    {
      std::shared_ptr<const Core::LinAlg::Vector<double>> X_source_mod =
          dynamic_cast<Mortar::StrategyBase&>(*strategy_ptr_).mesh_initialization();
      std::shared_ptr<const Core::LinAlg::Vector<double>> X_source_mod_noredist;
      if (X_source_mod != nullptr)
      {
        mesh_relocation_ =
            std::make_shared<Core::LinAlg::Vector<double>>(*global_state().dof_row_map());
        const auto gdiscret = global_state().get_discret();
        if (strategy_ptr_->par_redist())
        {
          std::shared_ptr<Core::LinAlg::Vector<double>> original_vec =
              std::make_shared<Core::LinAlg::Vector<double>>(
                  *(strategy_ptr_->non_redist_source_row_dofs()), true);

          Core::LinAlg::Export exporter(
              X_source_mod->get_map(), *strategy_ptr_->non_redist_source_row_dofs());

          original_vec->export_to(*X_source_mod, exporter, Core::LinAlg::CombineMode::insert);

          X_source_mod_noredist = original_vec;
        }
        else
        {
          X_source_mod_noredist = X_source_mod;
        }

        for (const auto& node : gdiscret->my_row_node_range())
        {
          for (int d = 0; d < strategy_ptr_->n_dim(); ++d)
          {
            int dof = gdiscret->dof(node.user_node(), d);
            if (strategy_ptr_->non_redist_source_row_dofs()->lid(dof) != -1)
            {
              mesh_relocation_->get_values()[mesh_relocation_->get_map().lid(dof)] =
                  node.x()[d] -
                  X_source_mod_noredist->get_values()[X_source_mod_noredist->get_map().lid(dof)];
            }
          }
        }

        apply_mesh_initialization(X_source_mod_noredist);
      }
    }
  }

  issetup_ = true;
}


/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::assemble_force(
    Core::LinAlg::Vector<double>& f, const double& timefac_np) const
{
  std::shared_ptr<const Core::LinAlg::Vector<double>> block_vec_ptr = nullptr;
  if (Teuchos::getIntegralValue<Mortar::AlgorithmType>(strategy().params(), "ALGORITHM") ==
          Mortar::algorithm_gpts ||
      strategy().is_penalty())
  {
    block_vec_ptr = strategy().get_rhs_block_ptr(CONTACT::VecBlockType::displ);
    // if there are no active contact contributions, we can skip this...
    FOUR_C_ASSERT(block_vec_ptr, "force not available");
    Core::LinAlg::assemble_my_vector(1.0, f, timefac_np, *block_vec_ptr);
  }
  else if (strategy().is_condensed_system())
  {
    // --- displ. - block ---------------------------------------------------
    block_vec_ptr = strategy().get_rhs_block_ptr(CONTACT::VecBlockType::displ);
    // if there are no active contact contributions, we can skip this...
    if (!block_vec_ptr) return;

    Core::LinAlg::assemble_my_vector(1.0, f, timefac_np, *block_vec_ptr);
  }
  else if (strategy().is_saddle_point_system())
  {
    // --- displ. - block ---------------------------------------------------
    block_vec_ptr = strategy().get_rhs_block_ptr(CONTACT::VecBlockType::displ);
    // if there are no active contact contributions, we can skip this...
    if (!block_vec_ptr) return;

    Core::LinAlg::assemble_my_vector(1.0, f, timefac_np, *block_vec_ptr);
  }
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::assemble_jacobian(
    Core::LinAlg::SparseOperator& jac, const double& timefac_np) const
{
  std::shared_ptr<Core::LinAlg::SparseMatrix> block_ptr = nullptr;
  // ---------------------------------------------------------------------
  // Penalty / gpts / Nitsche system: no additional/condensed dofs
  // ---------------------------------------------------------------------
  if (Teuchos::getIntegralValue<Mortar::AlgorithmType>(strategy().params(), "ALGORITHM") ==
          Mortar::algorithm_gpts ||
      strategy().is_penalty())
  {
    block_ptr = strategy().get_matrix_block_ptr(CONTACT::MatBlockType::displ_displ);
    if (strategy().is_penalty() && block_ptr == nullptr) return;
    std::shared_ptr<Core::LinAlg::SparseMatrix> jac_dd = global_state().extract_displ_block(jac);
    Core::LinAlg::matrix_add(*block_ptr, false, timefac_np, *jac_dd, 1.0);
  }
  // ---------------------------------------------------------------------
  // condensed system of equations
  // ---------------------------------------------------------------------
  else if (strategy().is_condensed_system())
  {
    // --- Kdd - block ---------------------------------------------------
    block_ptr = strategy().get_matrix_block_ptr(CONTACT::MatBlockType::displ_displ);
    if (block_ptr)
    {
      std::shared_ptr<Core::LinAlg::SparseMatrix> jac_dd_ptr =
          global_state().extract_displ_block(jac);
      Core::LinAlg::matrix_add(*block_ptr, false, timefac_np, *jac_dd_ptr, 1.0);
      // reset the block pointers, just to be on the safe side
      block_ptr = nullptr;
    }
  }
  // ---------------------------------------------------------------------
  // saddle-point system of equations or no contact contributions
  // ---------------------------------------------------------------------
  else if (strategy().system_type() == CONTACT::SystemType::saddlepoint)
  {
    // --- Kdd - block ---------------------------------------------------
    block_ptr = strategy().get_matrix_block_ptr(CONTACT::MatBlockType::displ_displ);
    if (block_ptr)
    {
      std::shared_ptr<Core::LinAlg::SparseMatrix> jac_dd_ptr =
          global_state().extract_displ_block(jac);
      Core::LinAlg::matrix_add(*block_ptr, false, timefac_np, *jac_dd_ptr, 1.0);
      // reset the block pointers, just to be on the safe side
      block_ptr = nullptr;
    }

    // --- Kdz - block ---------------------------------------------------
    block_ptr = strategy().get_matrix_block_ptr(CONTACT::MatBlockType::displ_lm);
    if (block_ptr)
    {
      //      block_ptr->Scale(timefac_np);
      global_state().assign_model_block(jac, *block_ptr, type(), Solid::MatBlockType::displ_lm);
      // reset the block pointer, just to be on the safe side
      block_ptr = nullptr;
    }

    // --- Kzd - block ---------------------------------------------------
    block_ptr = strategy().get_matrix_block_ptr(CONTACT::MatBlockType::lm_displ);
    if (block_ptr)
    {
      global_state().assign_model_block(jac, *block_ptr, type(), Solid::MatBlockType::lm_displ);
      // reset the block pointer, just to be on the safe side
      block_ptr = nullptr;
    }

    // --- Kzz - block ---------------------------------------------------
    block_ptr = strategy().get_matrix_block_ptr(CONTACT::MatBlockType::lm_lm);
    if (block_ptr)
    {
      global_state().assign_model_block(jac, *block_ptr, type(), Solid::MatBlockType::lm_lm);
      // reset the block pointer, just to be on the safe side
      block_ptr = nullptr;
    }
  }
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
const std::shared_ptr<CONTACT::Meshtying::AbstractStrategy>&
Solid::ModelEvaluator::Meshtying::strategy_ptr()
{
  check_init_setup();
  return strategy_ptr_;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
CONTACT::Meshtying::AbstractStrategy& Solid::ModelEvaluator::Meshtying::strategy()
{
  check_init_setup();
  return *strategy_ptr_;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
const CONTACT::Meshtying::AbstractStrategy& Solid::ModelEvaluator::Meshtying::strategy() const
{
  check_init_setup();
  return *strategy_ptr_;
}


/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Map>
Solid::ModelEvaluator::Meshtying::get_block_dof_row_map_ptr() const
{
  check_init_setup();
  if (strategy().lm_dof_row_map_ptr() == nullptr)
    return global_state().dof_row_map();
  else
  {
    auto systype = Teuchos::getIntegralValue<CONTACT::SystemType>(strategy().params(), "SYSTEM");

    if (systype == CONTACT::SystemType::saddlepoint)
      return strategy().lm_dof_row_map_ptr();
    else
      return global_state().dof_row_map();
  }
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Vector<double>>
Solid::ModelEvaluator::Meshtying::get_current_solution_ptr() const
{
  return nullptr;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Vector<double>>
Solid::ModelEvaluator::Meshtying::get_last_time_step_solution_ptr() const
{
  return nullptr;
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::run_pre_apply_jacobian_inverse(
    const Core::LinAlg::Vector<double>& rhs, Core::LinAlg::Vector<double>& result,
    const Core::LinAlg::Vector<double>& xold, const NOX::Nln::Group& grp)
{
  std::shared_ptr<Core::LinAlg::SparseMatrix> jac_dd = global_state().jacobian_displ_block();
  const_cast<CONTACT::Meshtying::AbstractStrategy&>(strategy())
      .run_pre_apply_jacobian_inverse(jac_dd, const_cast<Core::LinAlg::Vector<double>&>(rhs));
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::run_post_apply_jacobian_inverse(
    const Core::LinAlg::Vector<double>& rhs, Core::LinAlg::Vector<double>& result,
    const Core::LinAlg::Vector<double>& xold, const NOX::Nln::Group& grp)
{
  const_cast<CONTACT::Meshtying::AbstractStrategy&>(strategy())
      .run_post_apply_jacobian_inverse(result);
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::evaluate_force()
{
  strategy().evaluate_force(global_state().get_dis_np());
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::evaluate_force_stiff()
{
  strategy().evaluate_force_stiff(global_state().get_dis_np());
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::evaluate_stiff()
{
  strategy().evaluate_stiff(global_state().get_dis_np());
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::apply_mesh_initialization(
    std::shared_ptr<const Core::LinAlg::Vector<double>> X_source_mod)
{
  // check modified positions vector
  if (X_source_mod == nullptr) return;

  // create fully overlapping source node map
  std::shared_ptr<const Core::LinAlg::Map> source_map = strategy_ptr_->source_row_nodes_ptr();
  std::shared_ptr<Core::LinAlg::Map> all_reduce_source_map =
      Core::LinAlg::allreduce_e_map(*source_map);

  // export modified node positions to column map of problem discretization
  const Core::LinAlg::Map* dof_colmap = discret_ptr()->dof_col_map();
  const Core::LinAlg::Map* node_colmap = discret_ptr()->node_col_map();
  std::shared_ptr<Core::LinAlg::Vector<double>> X_source_mod_col =
      std::make_shared<Core::LinAlg::Vector<double>>(*dof_colmap, false);
  Core::LinAlg::export_to(*X_source_mod, *X_source_mod_col);

  const int numnode = all_reduce_source_map->num_my_elements();
  const int numdim = Global::Problem::instance()->n_dim();
  const Core::LinAlg::Vector<double>& gvector = *X_source_mod_col;

  // loop over all source nodes (for all procs)
  for (int index = 0; index < numnode; ++index)
  {
    int gid = all_reduce_source_map->gid(index);

    // only do something for nodes in my column map
    int ilid = node_colmap->lid(gid);
    if (ilid < 0) continue;

    Core::Nodes::Node* mynode = discret_ptr()->g_node(gid);

    // get degrees of freedom associated with this fluid/structure node
    std::vector<int> nodedofs = discret_ptr()->dof(0, mynode);
    std::vector<double> nvector(numdim, 0.0);

    // create new position vector
    for (int i = 0; i < numdim; ++i)
    {
      const int lid = gvector.get_map().lid(nodedofs[i]);

      if (lid < 0)
        FOUR_C_THROW("ERROR: Proc {}: Cannot find gid={} in Core::LinAlg::Vector<double>",
            Core::Communication::my_mpi_rank(gvector.get_comm()), nodedofs[i]);

      nvector[i] += gvector.local_values_as_span()[lid];
    }

    // set new reference position
    mynode->set_pos(nvector);
  }

  // re-initialize finite elements
  Core::Communication::ParObjectFactory::instance().initialize_elements(discret());
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::run_post_compute_x(const Core::LinAlg::Vector<double>& xold,
    const Core::LinAlg::Vector<double>& dir, const Core::LinAlg::Vector<double>& xnew)
{
  check_init_setup();

  strategy().run_post_compute_x(xold, dir, xnew);
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::remove_condensed_contributions_from_rhs(
    Core::LinAlg::Vector<double>& rhs)
{
  check_init_setup();

  strategy().remove_condensed_contributions_from_rhs(rhs);
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::determine_analytical_error(
    const Solid::ErrorEvaluator::Parameters& parameters, Solid::ErrorEvaluator::Results& results)
{
  FOUR_C_ASSERT_ALWAYS(!strategy().is_penalty(),
      "Analytical Lagrange multiplier error evaluation requires a Lagrange multiplier meshtying "
      "strategy.");

  const int function_id = parameters.evaluate_error_analytical_lagrange_multiplier_function_id;

  if (parameters.evaluate_error_analytical && function_id != -1)
  {
    results.integrated_squared_error_lagrange_multipliers =
        strategy().evaluate_lagrange_multiplier_error_squared(
            function_id, global_state().get_time_np());

    results.number_of_degrees_of_freedom_lagrange_multiplier =
        strategy().lagrange_multiplier()->get_map().num_global_elements();
  }
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::write_restart(
    Core::IO::DiscretizationWriter& iowriter, const bool& forced_writerestart) const
{
  if (mesh_relocation_ != nullptr)
    iowriter.write_vector("mesh_relocation", mesh_relocation_);
  else
  {
    std::shared_ptr<Core::LinAlg::Vector<double>> tmp =
        std::make_shared<Core::LinAlg::Vector<double>>(*discret().dof_row_map(), true);
    iowriter.write_vector("mesh_relocation", tmp);
  }
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::read_restart(Core::IO::DiscretizationReader& ioreader)
{
  mesh_relocation_ = std::make_shared<Core::LinAlg::Vector<double>>(*discret().dof_row_map(), true);
  ioreader.read_vector(mesh_relocation_, "mesh_relocation");

  strategy_ptr_->set_state(Mortar::state_new_displacement, *mesh_relocation_);
  strategy_ptr_->mortar_coupling(mesh_relocation_);
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void Solid::ModelEvaluator::Meshtying::set_time_integration_info(
    CONTACT::Meshtying::AbstractStrategy& strategy) const
{
  strategy.set_time_integration_info(integrator().get_int_param());
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
double Solid::ModelEvaluator::Meshtying::evaluate_lagrange_multiplier_error_squared(
    const int analytical_function_id, const double time)
{
  check_init_setup();

  return strategy().evaluate_lagrange_multiplier_error_squared(analytical_function_id, time);
}

FOUR_C_NAMESPACE_CLOSE
