// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_contact_penalty_strategy.hpp"

#include "4C_contact_defines.hpp"
#include "4C_contact_element.hpp"
#include "4C_contact_input.hpp"
#include "4C_contact_interface.hpp"
#include "4C_contact_node.hpp"
#include "4C_contact_paramsinterface.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_global_data.hpp"
#include "4C_linalg_fevector.hpp"
#include "4C_linalg_sparsematrix.hpp"
#include "4C_linalg_utils_sparse_algebra_create.hpp"
#include "4C_linalg_utils_sparse_algebra_manipulation.hpp"
#include "4C_linalg_utils_sparse_algebra_math.hpp"
#include "4C_mortar_defines.hpp"
#include "4C_mortar_utils.hpp"
#include "4C_structure_new_input.hpp"

#include <algorithm>
#include <set>

FOUR_C_NAMESPACE_OPEN

/*----------------------------------------------------------------------*
 | ctor (public)                                              popp 05/09|
 *----------------------------------------------------------------------*/
CONTACT::PenaltyStrategy::PenaltyStrategy(const Core::LinAlg::Map* dof_row_map,
    const Core::LinAlg::Map* NodeRowMap, Teuchos::ParameterList params,
    std::vector<std::shared_ptr<CONTACT::Interface>> interface, const int spatialDim,
    const MPI_Comm& comm, const double alphaf, const int maxdof)
    : AbstractStrategy(std::make_shared<CONTACT::AbstractStrategyDataContainer>(), dof_row_map,
          NodeRowMap, params, spatialDim, comm, alphaf, maxdof),
      interface_(interface),
      constrnorm_(0.0),
      constrnormtan_(0.0),
      initialpenalty_(PenaltyStrategy::params().get<double>("PENALTYPARAM")),
      initialpenaltytan_(PenaltyStrategy::params().get<double>("PENALTYPARAMTAN"))
{
  // empty constructor
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
CONTACT::PenaltyStrategy::PenaltyStrategy(
    const std::shared_ptr<CONTACT::AbstractStrategyDataContainer>& data_ptr,
    const Core::LinAlg::Map* dof_row_map, const Core::LinAlg::Map* NodeRowMap,
    Teuchos::ParameterList params, std::vector<std::shared_ptr<CONTACT::Interface>> interface,
    const int spatialDim, const MPI_Comm& comm, const double alphaf, const int maxdof)
    : AbstractStrategy(data_ptr, dof_row_map, NodeRowMap, params, spatialDim, comm, alphaf, maxdof),
      interface_(interface),
      constrnorm_(0.0),
      constrnormtan_(0.0),
      initialpenalty_(PenaltyStrategy::params().get<double>("PENALTYPARAM")),
      initialpenaltytan_(PenaltyStrategy::params().get<double>("PENALTYPARAMTAN"))
{
  // empty constructor
}


/*----------------------------------------------------------------------*
 |  save the gap-scaling kappa from reference config          popp 06/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::save_reference_state(
    std::shared_ptr<const Core::LinAlg::Vector<double>> dis)
{
  // initialize the displacement field
  set_state(Mortar::state_new_displacement, *dis);

  // kappa will be the shape function integral on the source sides
  // (1) build the nodal information
  for (int i = 0; i < (int)interface_.size(); ++i)
  {
    // interface needs to be complete
    if (!interface_[i]->filled() && Core::Communication::my_mpi_rank(get_comm()) == 0)
      FOUR_C_THROW("fill_complete() not called on interface %", i);

    // do the computation of nodal shape function integral
    // (for convenience, the results will be stored in nodal gap)

    // loop over proc's source elements of the interface for integration
    // use standard column map to include processor's ghosted elements
    for (int j = 0; j < interface_[i]->source_col_elements()->num_my_elements(); ++j)
    {
      int gid1 = interface_[i]->source_col_elements()->gid(j);
      Core::Elements::Element* ele1 = interface_[i]->discret().g_element(gid1);
      if (!ele1) FOUR_C_THROW("Cannot find source element with gid %", gid1);
      Element* source_element = dynamic_cast<Element*>(ele1);

      interface_[i]->integrate_kappa_penalty(*source_element);
    }

    // loop over all source row nodes on the current interface
    for (int j = 0; j < interface_[i]->source_row_nodes()->num_my_elements(); ++j)
    {
      int gid = interface_[i]->source_row_nodes()->gid(j);
      Core::Nodes::Node* node = interface_[i]->discret().g_node(gid);
      if (!node) FOUR_C_THROW("Cannot find node with gid %", gid);
      Node* cnode = dynamic_cast<Node*>(node);

      // get nodal weighted gap
      // (this is where we stored the shape function integrals)
      double gap = cnode->data().getg();

      // store kappa as the inverse of gap
      // (this removes the scaling introduced by weighting the gap!!!)
      cnode->data().kappa() = 1.0 / gap;

      // std::cout << "S-NODE #" << gid << " kappa=" << cnode->Data().Kappa() << std::endl;
    }
  }
}

/*----------------------------------------------------------------------*
 | evaluate relative movement in predictor step               popp 04/10|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::predict_relative_movement()
{
  // only for frictional contact
  if (friction_ == false) return;

  // call evaluation method of base class
  evaluate_relative_movement();

  return;
}

/*----------------------------------------------------------------------*
 | initialize global contact variables for next Newton step   popp 06/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::initialize()
{
  // (re)setup global matrices containing fc derivatives
  // must use FE_MATRIX type here, as we will do non-local assembly!
  lindmatrix_ = std::make_shared<Core::LinAlg::SparseMatrix>(
      *gsdofrowmap_, 100, true, false, Core::LinAlg::SparseMatrix::FE_MATRIX);
  linmmatrix_ = std::make_shared<Core::LinAlg::SparseMatrix>(
      *gtdofrowmap_, 100, true, false, Core::LinAlg::SparseMatrix::FE_MATRIX);

  // (re)setup global vector containing lagrange multipliers
  z_ = std::make_shared<Core::LinAlg::Vector<double>>(*gsdofrowmap_, true);

  // (re)setup global matrix containing lagrange multiplier derivatives
  linzmatrix_ = std::make_shared<Core::LinAlg::SparseMatrix>(*gsdofrowmap_, 100);

  return;
}

void CONTACT::PenaltyStrategy::reserve_linz_rows()
{
  if (Core::LinAlg::SparseMatrix::default_crs_storage_profile() !=
      Core::LinAlg::SparseMatrix::StorageProfile::static_profile)
    return;

  std::vector<std::set<int>> columns_per_row(gsdofrowmap_->num_my_elements());
  for (const auto& interface : interface_)
  {
    for (int i = 0; i < interface->source_row_nodes()->num_my_elements(); ++i)
    {
      const int gid = interface->source_row_nodes()->gid(i);
      auto* node = dynamic_cast<Node*>(interface->discret().g_node(gid));
      if (!node) FOUR_C_THROW("Cannot find contact node {}", gid);

      const auto& derivatives = node->data().get_deriv_z();
      if (derivatives.empty()) continue;
      for (int k = 0; k < node->num_dof(); ++k)
      {
        const int row = gsdofrowmap_->lid(node->dofs()[k]);
        if (row < 0) FOUR_C_THROW("LinZ row {} is not owned locally", node->dofs()[k]);
        for (const auto& [column, value] : derivatives.at(k)) columns_per_row[row].insert(column);
      }
    }
  }

  std::vector<int> capacities;
  capacities.reserve(columns_per_row.size());
  for (const auto& columns : columns_per_row)
    capacities.push_back(std::max(100, static_cast<int>(columns.size())));
  linzmatrix_ = std::make_shared<Core::LinAlg::SparseMatrix>(
      *gsdofrowmap_, capacities, Core::LinAlg::SparseMatrix::StorageProfile::static_profile);
}

/*----------------------------------------------------------------------*
 | evaluate contact and create linear system                  popp 06/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::evaluate_contact(
    std::shared_ptr<Core::LinAlg::SparseOperator>& kteff,
    std::shared_ptr<Core::LinAlg::Vector<double>>& feff)
{
  // in the beginning of this function, the regularized contact forces
  // in normal and tangential direction are evaluated from geometric
  // measures (gap and relative tangential velocity). Here, also active and
  // slip nodes are detected. Then, the insertion of the according stiffness
  // blocks takes place.

  bool isincontact = false;
  bool activesetchange = false;

  for (const auto& interface : interface_)
  {
    bool localisincontact = false;
    bool localactivesetchange = false;

    // evaluate lagrange multipliers (regularized forces) in normal direction
    // and nodal derivz matrix values, store them in nodes
    interface->assemble_reg_normal_forces(localisincontact, localactivesetchange);

    // evaluate lagrange multipliers (regularized forces) in tangential direction
    auto soltype = Teuchos::getIntegralValue<CONTACT::SolvingStrategy>(params(), "STRATEGY");

    if (friction_ and (soltype == CONTACT::SolvingStrategy::penalty or
                          soltype == CONTACT::SolvingStrategy::multiscale))
      interface->assemble_reg_tangent_forces_penalty();

    if (friction_ and soltype == CONTACT::SolvingStrategy::uzawa)
      interface->assemble_reg_tangent_forces_uzawa();

    isincontact = isincontact || localisincontact;
    activesetchange = activesetchange || localactivesetchange;
  }

  // broadcast contact status & active set change
  int globalcontact, globalchange = 0;
  int localcontact = isincontact;
  int localchange = activesetchange;

  globalcontact = Core::Communication::sum_all(localcontact, get_comm());
  globalchange = Core::Communication::sum_all(localchange, get_comm());

  if (globalcontact >= 1)
  {
    isincontact_ = true;
    wasincontact_ = true;
  }
  else
    isincontact_ = false;

  if ((Core::Communication::my_mpi_rank(get_comm()) == 0) && (globalchange >= 1))
    std::cout << "ACTIVE CONTACT SET HAS CHANGED..." << std::endl;

  // (re)setup active global Core::LinAlg::Maps
  // the map of global active nodes is needed for the penalty case, too.
  // this is due to the fact that we want to monitor the constraint norm
  // of the active nodes
  gactivenodes_ = nullptr;
  gslipnodes_ = nullptr;
  gactivedofs_ = nullptr;

  // update active sets of all interfaces
  // (these maps are NOT allowed to be overlapping !!!)
  for (const auto& interface : interface_)
  {
    interface->build_active_set();
    gactivenodes_ = Core::LinAlg::merge_map(gactivenodes_, interface->active_nodes(), false);
    gactivedofs_ = Core::LinAlg::merge_map(gactivedofs_, interface->active_dofs(), false);
    gslipnodes_ = Core::LinAlg::merge_map(gslipnodes_, interface->slip_nodes(), false);
  }

  // check if contact contributions are present,
  // if not we can skip this routine to speed things up
  if (!is_in_contact() && !was_in_contact() && !was_in_contact_last_time_step()) return;

  // since we will modify the graph of kteff by adding additional
  // meshtyong stiffness entries, we have to uncomplete it
  kteff->un_complete();

  // assemble contact quantities on all interfaces
  reserve_linz_rows();
  for (const auto& interface : interface_)
  {
    // assemble global lagrangian multiplier vector
    interface->assemble_lm(*z_);
    // assemble global derivatives of lagrangian multipliers
    interface->assemble_lin_z(*linzmatrix_);
    // assemble global derivatives of mortar D and M matrices
    interface->assemble_lin_dm(*lindmatrix_, *linmmatrix_);
  }

  // fill_complete() global matrices LinD, LinM, LinZ
  lindmatrix_->complete(*gstdofrowmap_, *gsdofrowmap_);
  linmmatrix_->complete(*gstdofrowmap_, *gtdofrowmap_);
  linzmatrix_->complete(*gstdofrowmap_, *gsdofrowmap_);

  //----------------------------------------------------------------------
  // CHECK IF WE NEED TRANSFORMATION MATRICES FOR SOURCE DISPLACEMENT DOFS
  //----------------------------------------------------------------------
  // Concretely, we apply the following transformations:
  // LinD      ---->   T^(-T) * LinD
  // D         ---->   D * T^(-1)
  //----------------------------------------------------------------------
  if (is_dual_quad_source_trafo())
  {
    // modify lindmatrix_ and dmatrix_
    std::shared_ptr<Core::LinAlg::SparseMatrix> temp1 =
        Core::LinAlg::matrix_multiply(*invtrafo_, true, *lindmatrix_, false, false, false, true);
    std::shared_ptr<Core::LinAlg::SparseMatrix> temp2 =
        Core::LinAlg::matrix_multiply(*dmatrix_, false, *invtrafo_, false, false, false, true);
    lindmatrix_ = temp1;
    dmatrix_ = temp2;
  }

#ifdef CONTACTFDPENALTYTRAC
  auto ftype = Teuchos::getIntegralValue<CONTACT::FrictionType>(Params(), "FRICTION");

  // check derivatives of penalty traction
  for (int i = 0; i < (int)interface_.size(); ++i)
  {
    if (IsInContact())
    {
      if (ftype == CONTACT::FrictionType::coulomb)
      {
        std::cout << "LINZMATRIX" << *linzmatrix_ << std::endl;
        interface_[i]->fd_check_penalty_trac_fric();
      }
      else if (ftype == CONTACT::FrictionType::none)
      {
        std::cout << "-- CONTACTFDDERIVZ --------------------" << std::endl;
        interface_[i]->fd_check_penalty_trac_nor();
        std::cout << "-- CONTACTFDDERIVZ --------------------" << std::endl;
      }
      else
        FOUR_C_THROW("Error: FD Check for this friction type not implemented!");
    }
  }
#endif

  // **********************************************************************
  // Build Contact Stiffness #1
  // **********************************************************************
  // involving contributions of derivatives of D and M:
  //  Kc,1 = delta[ 0 -M(transpose) D] * LM

  // transform if necessary
  if (parallel_redistribution_status())
  {
    lindmatrix_ = Core::LinAlg::matrix_row_transform(*lindmatrix_, *non_redist_gsdofrowmap_);
    linmmatrix_ = Core::LinAlg::matrix_row_transform(*linmmatrix_, *non_redist_gtdofrowmap_);
  }

  // add to kteff
  kteff->add(*lindmatrix_, false, 1.0 - alphaf_, 1.0);
  kteff->add(*linmmatrix_, false, 1.0 - alphaf_, 1.0);

  // **********************************************************************
  // Build Contact Stiffness #2
  // **********************************************************************
  // involving contributions of derivatives of lagrange multipliers:
  //  Kc,2= [ 0 -M(transpose) D] * deltaLM

  // multiply Mortar matrices D and M with LinZ
  std::shared_ptr<Core::LinAlg::SparseMatrix> dtilde =
      Core::LinAlg::matrix_multiply(*dmatrix_, true, *linzmatrix_, false, false, false, true);
  std::shared_ptr<Core::LinAlg::SparseMatrix> mtilde =
      Core::LinAlg::matrix_multiply(*mmatrix_, true, *linzmatrix_, false, false, false, true);

  // transform if necessary
  if (parallel_redistribution_status())
  {
    dtilde = Core::LinAlg::matrix_row_transform(*dtilde, *non_redist_gsdofrowmap_);
    mtilde = Core::LinAlg::matrix_row_transform(*mtilde, *non_redist_gtdofrowmap_);
  }

  // add to kteff
  kteff->add(*dtilde, false, 1.0 - alphaf_, 1.0);
  kteff->add(*mtilde, false, -(1.0 - alphaf_), 1.0);

  // **********************************************************************
  // Build RHS
  // **********************************************************************
  // feff += -alphaf * fc,n - (1-alphaf) * fc,n+1,k

  {
    // we initialize fcmdold with dold-rowmap instead of gsdofrowmap
    // (this way, possible self contact is automatically included)

    Core::LinAlg::Vector<double> fcmdold(dold_->row_map());
    dold_->multiply(true, *zold_, fcmdold);
    Core::LinAlg::Vector<double> fcmdoldtemp(*problem_dofs());
    Core::LinAlg::export_to(fcmdold, fcmdoldtemp);
    feff->update(-alphaf_, fcmdoldtemp, 1.0);
  }

  {
    // we initialize fcmmold with mold-domainmap instead of gmdofrowmap
    // (this way, possible self contact is automatically included)

    Core::LinAlg::Vector<double> fcmmold(mold_->domain_map());
    mold_->multiply(true, *zold_, fcmmold);
    Core::LinAlg::Vector<double> fcmmoldtemp(*problem_dofs());
    Core::LinAlg::export_to(fcmmold, fcmmoldtemp);
    feff->update(alphaf_, fcmmoldtemp, 1.0);
  }

  {
    Core::LinAlg::Vector<double> fcmd(*gsdofrowmap_);
    dmatrix_->multiply(true, *z_, fcmd);
    Core::LinAlg::Vector<double> fcmdtemp(*problem_dofs());
    Core::LinAlg::export_to(fcmd, fcmdtemp);
    feff->update(-(1 - alphaf_), fcmdtemp, 1.0);
  }

  {
    std::shared_ptr<Core::LinAlg::Vector<double>> fcmm =
        std::make_shared<Core::LinAlg::Vector<double>>(*gtdofrowmap_, true);
    mmatrix_->multiply(true, *z_, *fcmm);
    Core::LinAlg::Vector<double> fcmmtemp(*problem_dofs());
    Core::LinAlg::export_to(*fcmm, fcmmtemp);
    feff->update(1 - alphaf_, fcmmtemp, 1.0);
  }

  return;
}

/*----------------------------------------------------------------------*
 | evaluate frictional contact and create linear system gitterle   10/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::evaluate_friction(
    std::shared_ptr<Core::LinAlg::SparseOperator>& kteff,
    std::shared_ptr<Core::LinAlg::Vector<double>>& feff)
{
  // this is almost the same as in the frictionless contact
  // whereas we chose the evaluate_contact routine with
  // one difference

  // check if friction should be applied
  auto ftype = Teuchos::getIntegralValue<CONTACT::FrictionType>(params(), "FRICTION");

  // coulomb friction case
  if (ftype == CONTACT::FrictionType::coulomb || ftype == CONTACT::FrictionType::stick)
  {
    evaluate_contact(kteff, feff);
  }
  else if (ftype == CONTACT::FrictionType::tresca)
  {
    FOUR_C_THROW(
        "Error in AbstractStrategy::Evaluate: Penalty Strategy for"
        " Tresca friction not yet implemented");
  }
  else
    FOUR_C_THROW("Error in AbstractStrategy::Evaluate: Unknown friction type");

  return;
}

/*----------------------------------------------------------------------*
 | reset penalty parameter to initial value                    popp 08/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::reset_penalty()
{
  // reset penalty parameter in strategy
  params().set<double>("PENALTYPARAM", initial_penalty());
  params().set<double>("PENALTYPARAMTAN", initial_penalty_tan());

  // reset penalty parameter in all interfaces
  for (const auto& interface : interface_)
  {
    interface->interface_params().set<double>("PENALTYPARAM", initial_penalty());
    interface->interface_params().set<double>("PENALTYPARAMTAN", initial_penalty_tan());
  }
}

/*----------------------------------------------------------------------*
 | modify penalty parameter to initial value                    mhv 03/16|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::modify_penalty()
{
  // generate random number between 0.95 and 1.05
  double randnum = ((double)rand() / (double)RAND_MAX) * 0.1 + 0.95;
  double pennew = randnum * initial_penalty();

  // modify penalty parameter in strategy
  params().set<double>("PENALTYPARAM", pennew);
  params().set<double>("PENALTYPARAMTAN", pennew);

  // modify penalty parameter in all interfaces
  for (const auto& interface : interface_)
  {
    interface->interface_params().set<double>("PENALTYPARAM", pennew);
    interface->interface_params().set<double>("PENALTYPARAMTAN", pennew);
  }
}

/*----------------------------------------------------------------------*
 | initialize second, third,... Uzawa step                     popp 01/10|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::initialize_uzawa(
    std::shared_ptr<Core::LinAlg::SparseOperator>& kteff,
    std::shared_ptr<Core::LinAlg::Vector<double>>& feff)
{
  // remove old stiffness terms
  // (FIXME: redundant code to evaluate_contact(), expect for minus sign)

  // since we will modify the graph of kteff by adding additional
  // meshtying stiffness entries, we have to uncomplete it
  kteff->un_complete();

  // remove contact stiffness #1 from kteff
  kteff->add(*lindmatrix_, false, -(1.0 - alphaf_), 1.0);
  kteff->add(*linmmatrix_, false, -(1.0 - alphaf_), 1.0);

  // multiply Mortar matrices D and M with LinZ
  std::shared_ptr<Core::LinAlg::SparseMatrix> dtilde =
      Core::LinAlg::matrix_multiply(*dmatrix_, true, *linzmatrix_, false, false, false, true);
  std::shared_ptr<Core::LinAlg::SparseMatrix> mtilde =
      Core::LinAlg::matrix_multiply(*mmatrix_, true, *linzmatrix_, false, false, false, true);

  // transform if necessary
  if (parallel_redistribution_status())
  {
    dtilde = Core::LinAlg::matrix_row_transform(*dtilde, *non_redist_gsdofrowmap_);
    mtilde = Core::LinAlg::matrix_row_transform(*mtilde, *non_redist_gtdofrowmap_);
  }

  // remove contact stiffness #2 from kteff
  kteff->add(*dtilde, false, -(1.0 - alphaf_), 1.0);
  kteff->add(*mtilde, false, (1.0 - alphaf_), 1.0);

  // remove old force terms
  // (FIXME: redundant code to evaluate_contact(), expect for minus sign)

  Core::LinAlg::Vector<double> fcmdold(dold_->row_map());
  dold_->multiply(true, *zold_, fcmdold);
  Core::LinAlg::Vector<double> fcmdoldtemp(*problem_dofs());
  Core::LinAlg::export_to(fcmdold, fcmdoldtemp);
  feff->update(alphaf_, fcmdoldtemp, 1.0);

  Core::LinAlg::Vector<double> fcmmold(mold_->domain_map());
  mold_->multiply(true, *zold_, fcmmold);
  Core::LinAlg::Vector<double> fcmmoldtemp(*problem_dofs());
  Core::LinAlg::export_to(fcmmold, fcmmoldtemp);
  feff->update(-alphaf_, fcmmoldtemp, 1.0);

  Core::LinAlg::Vector<double> fcmd(*gsdofrowmap_);
  dmatrix_->multiply(true, *z_, fcmd);
  Core::LinAlg::Vector<double> fcmdtemp(*problem_dofs());
  Core::LinAlg::export_to(fcmd, fcmdtemp);
  feff->update(1 - alphaf_, fcmdtemp, 1.0);

  std::shared_ptr<Core::LinAlg::Vector<double>> fcmm =
      std::make_shared<Core::LinAlg::Vector<double>>(*gtdofrowmap_, true);
  mmatrix_->multiply(true, *z_, *fcmm);
  Core::LinAlg::Vector<double> fcmmtemp(*problem_dofs());
  Core::LinAlg::export_to(*fcmm, fcmmtemp);
  feff->update(-(1 - alphaf_), fcmmtemp, 1.0);

  // reset some matrices
  // must use FE_MATRIX type here, as we will do non-local assembly!
  lindmatrix_ = std::make_shared<Core::LinAlg::SparseMatrix>(
      *gsdofrowmap_, 100, true, false, Core::LinAlg::SparseMatrix::FE_MATRIX);
  linmmatrix_ = std::make_shared<Core::LinAlg::SparseMatrix>(
      *gtdofrowmap_, 100, true, false, Core::LinAlg::SparseMatrix::FE_MATRIX);

  // reset nodal derivZ values
  for (const auto& interface : interface_)
  {
    for (int j = 0; j < interface->source_col_nodes_bound()->num_my_elements(); ++j)
    {
      int gid = interface->source_col_nodes_bound()->gid(j);
      Core::Nodes::Node* node = interface->discret().g_node(gid);
      if (!node) FOUR_C_THROW("Cannot find node with gid %", gid);
      Node* cnode = dynamic_cast<Node*>(node);

      for (auto& deriv_z_component : cnode->data().get_deriv_z()) deriv_z_component.clear();
      (cnode->data().get_deriv_z()).resize(0);
    }
  }

  // now redo initialize()
  initialize();

  // and finally redo evaluate()
  std::shared_ptr<Core::LinAlg::Vector<double>> nullvec = nullptr;
  evaluate(kteff, feff, nullvec);

  // complete stiffness matrix
  kteff->complete();

  return;
}

/*----------------------------------------------------------------------*
 | evaluate L2-norm of active constraints                     popp 08/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::update_constraint_norm(int uzawaiter)
{
  // initialize parameters
  double cnorm = 0.0;
  double cnormtan = 0.0;
  bool updatepenalty = false;
  bool updatepenaltytan = false;
  double ppcurr = params().get<double>("PENALTYPARAM");
  double ppcurrtan = params().get<double>("PENALTYPARAMTAN");

  // gactivenodes_ is undefined
  if (gactivenodes_ == nullptr)
  {
    constrnorm_ = 0;
    constrnormtan_ = 0;
  }

  // gactivenodes_ has no elements
  else if (gactivenodes_->num_global_elements() == 0)
  {
    constrnorm_ = 0;
    constrnormtan_ = 0;
  }

  // gactivenodes_ has at least one element
  else
  {
    // export weighted gap vector to gactiveN-map
    std::shared_ptr<Core::LinAlg::Vector<double>> gact;
    if (constr_direction_ == CONTACT::ConstraintDirection::xyz)
    {
      gact = std::make_shared<Core::LinAlg::Vector<double>>(*gactivedofs_, true);
      Core::LinAlg::export_to(*wgap_, *gact);
    }
    else
    {
      gact = std::make_shared<Core::LinAlg::Vector<double>>(*gactivenodes_, true);
      if (gact->global_length()) Core::LinAlg::export_to(*wgap_, *gact);
    }

    // compute constraint norm
    gact->norm_2(&cnorm);

    // Evaluate norm in tangential direction for frictional contact
    if (friction_)
    {
      for (const auto& interface : interface_) interface->evaluate_tangent_norm(cnormtan);

      cnormtan = sqrt(cnormtan);
    }

    //********************************************************************
    // adaptive update of penalty parameter
    // (only for Uzawa Augmented Lagrange strategy)
    //********************************************************************
    auto soltype = Teuchos::getIntegralValue<CONTACT::SolvingStrategy>(params(), "STRATEGY");

    if (soltype == CONTACT::SolvingStrategy::uzawa)
    {
      // check convergence of cnorm and update penalty parameter
      // only do this for second, third, ... Uzawa iteration
      // cf. Wriggers, Computational Contact Mechanics, 2nd edition (2006), p. 340
      if ((uzawaiter >= 2) && (cnorm > 0.25 * constraint_norm()))
      {
        updatepenalty = true;

        // update penalty parameter in strategy
        params().set<double>("PENALTYPARAM", 10 * ppcurr);

        // update penalty parameter in all interfaces
        for (const auto& interface : interface_)
        {
          double ippcurr = interface->interface_params().get<double>("PENALTYPARAM");
          if (ippcurr != ppcurr) FOUR_C_THROW("Something wrong with penalty parameter");
          interface->interface_params().set<double>("PENALTYPARAM", 10 * ippcurr);
        }
        // in the case of frictional contact, the tangential penalty
        // parameter is also dated up when this is done for the normal one
        if (friction_)
        {
          updatepenaltytan = true;

          // update penalty parameter in strategy
          params().set<double>("PENALTYPARAMTAN", 10 * ppcurrtan);

          // update penalty parameter in all interfaces
          for (const auto& interface : interface_)
          {
            double ippcurrtan = interface->interface_params().get<double>("PENALTYPARAMTAN");
            if (ippcurrtan != ppcurrtan) FOUR_C_THROW("Something wrong with penalty parameter");
            interface->interface_params().set<double>("PENALTYPARAMTAN", 10 * ippcurrtan);
          }
        }
      }
    }
    //********************************************************************

    // update constraint norm
    constrnorm_ = cnorm;
    constrnormtan_ = cnormtan;
  }

  // output to screen
  if (Core::Communication::my_mpi_rank(get_comm()) == 0)
  {
    std::cout << "********************************************\n";
    std::cout << "Normal Constraint Norm: " << cnorm << "\n";
    if (friction_) std::cout << "Tangential Constraint Norm: " << cnormtan << "\n";
    if (updatepenalty)
      std::cout << "Updated normal penalty parameter: " << ppcurr << " -> "
                << params().get<double>("PENALTYPARAM") << "\n";
    if (updatepenaltytan == true && friction_)
      std::cout << "Updated tangential penalty parameter: " << ppcurrtan << " -> "
                << params().get<double>("PENALTYPARAMTAN") << "\n";
    std::cout << "********************************************\n";
  }

  return;
}

/*----------------------------------------------------------------------*
 | store Lagrange multipliers for next Uzawa step             popp 08/09|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::update_uzawa_augmented_lagrange()
{
  // store current LM into Uzawa LM
  // (note that this is also done after the last Uzawa step of one
  // time step and thus also gives the guess for the initial
  // Lagrange multiplier lambda_0 of the next time step)
  zuzawa_ = std::make_shared<Core::LinAlg::Vector<double>>(*z_);
  store_nodal_quantities(Mortar::StrategyBase::lmuzawa);

  return;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::evaluate_force(CONTACT::ParamsInterface& cparams)
{
  //---------------------------------------------------------------
  // For selfcontact the target/source sets are updated within the -
  // contact search, see SelfBinaryTree.                          -
  // Therefore, we have to initialize the mortar matrices after   -
  // interface evaluations.                                       -
  //---------------------------------------------------------------
  if (is_self_contact())
  {
    initialize_and_evaluate_interface();  // evaluate mortar terms (integrate...)
    initialize_mortar();                  // initialize mortar matrices and vectors
    assemble_mortar();                    // assemble mortar terms into global matrices
  }
  else
  {
    initialize_mortar();                  // initialize mortar matrices and vectors
    initialize_and_evaluate_interface();  // evaluate mortar terms (integrate...)
    assemble_mortar();                    // assemble mortar terms into global matrices
  }

  // evaluate relative movement for friction
  if (cparams.is_predictor())
    predict_relative_movement();
  else
    evaluate_relative_movement();

  // update active set
  update_active_set_semi_smooth();

  // apply contact forces and stiffness
  initialize();  // init lin-matrices

  // assemble force and stiffness
  assemble();

  return;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::assemble()
{
  fc_ = std::make_shared<Core::LinAlg::Vector<double>>(*problem_dofs());
  kc_ = std::make_shared<Core::LinAlg::SparseMatrix>(*problem_dofs(), 100, true, true);

  // in the beginning of this function, the regularized contact forces
  // in normal and tangential direction are evaluated from geometric
  // measures (gap and relative tangential velocity). Here, also active and
  // slip nodes are detected. Then, the insertion of the according stiffness
  // blocks takes place.

  bool isincontact = false;
  bool activesetchange = false;

  for (const auto& interface : interface_)
  {
    bool localisincontact = false;
    bool localactivesetchange = false;

    // evaluate lagrange multipliers (regularized forces) in normal direction
    // and nodal derivz matrix values, store them in nodes
    interface->assemble_reg_normal_forces(localisincontact, localactivesetchange);

    // evaluate lagrange multipliers (regularized forces) in tangential direction
    auto soltype = Teuchos::getIntegralValue<CONTACT::SolvingStrategy>(params(), "STRATEGY");

    if (friction_ and (soltype == CONTACT::SolvingStrategy::penalty or
                          soltype == CONTACT::SolvingStrategy::multiscale))
      interface->assemble_reg_tangent_forces_penalty();

    if (friction_ and soltype == CONTACT::SolvingStrategy::uzawa)
      interface->assemble_reg_tangent_forces_uzawa();

    isincontact = isincontact || localisincontact;
    activesetchange = activesetchange || localactivesetchange;
  }

  // broadcast contact status & active set change
  int globalcontact, globalchange = 0;
  int localcontact = isincontact;
  int localchange = activesetchange;

  globalcontact = Core::Communication::sum_all(localcontact, get_comm());
  globalchange = Core::Communication::sum_all(localchange, get_comm());

  if (globalcontact >= 1)
  {
    isincontact_ = true;
    wasincontact_ = true;
  }
  else
    isincontact_ = false;

  if ((Core::Communication::my_mpi_rank(get_comm()) == 0) && (globalchange >= 1))
    std::cout << "ACTIVE CONTACT SET HAS CHANGED..." << std::endl;

  // (re)setup active global Core::LinAlg::Maps
  // the map of global active nodes is needed for the penalty case, too.
  // this is due to the fact that we want to monitor the constraint norm
  // of the active nodes
  gactivenodes_ = nullptr;
  gslipnodes_ = nullptr;
  gactivedofs_ = nullptr;

  // update active sets of all interfaces
  // (these maps are NOT allowed to be overlapping !!!)
  for (const auto& interface : interface_)
  {
    interface->build_active_set();
    gactivenodes_ = Core::LinAlg::merge_map(gactivenodes_, interface->active_nodes(), false);
    gactivedofs_ = Core::LinAlg::merge_map(gactivedofs_, interface->active_dofs(), false);
    gslipnodes_ = Core::LinAlg::merge_map(gslipnodes_, interface->slip_nodes(), false);
  }

  // check if contact contributions are present,
  // if not we can skip this routine to speed things up
  if (!is_in_contact() && !was_in_contact() && !was_in_contact_last_time_step()) return;

  // assemble contact quantities on all interfaces
  reserve_linz_rows();
  for (const auto& interface : interface_)
  {
    // assemble global lagrangian multiplier vector
    interface->assemble_lm(*z_);
    // assemble global derivatives of lagrangian multipliers
    interface->assemble_lin_z(*linzmatrix_);
    // assemble global derivatives of mortar D and M matrices
    interface->assemble_lin_dm(*lindmatrix_, *linmmatrix_);
  }

  // fill_complete() global matrices LinD, LinM, LinZ
  lindmatrix_->complete(*gstdofrowmap_, *gsdofrowmap_);
  linmmatrix_->complete(*gstdofrowmap_, *gtdofrowmap_);
  linzmatrix_->complete(*gstdofrowmap_, *gsdofrowmap_);

  //----------------------------------------------------------------------
  // CHECK IF WE NEED TRANSFORMATION MATRICES FOR SOURCE DISPLACEMENT DOFS
  //----------------------------------------------------------------------
  // Concretely, we apply the following transformations:
  // LinD      ---->   T^(-T) * LinD
  // D         ---->   D * T^(-1)
  //----------------------------------------------------------------------
  if (is_dual_quad_source_trafo())
  {
    // modify lindmatrix_ and dmatrix_
    std::shared_ptr<Core::LinAlg::SparseMatrix> temp1 =
        Core::LinAlg::matrix_multiply(*invtrafo_, true, *lindmatrix_, false, false, false, true);
    std::shared_ptr<Core::LinAlg::SparseMatrix> temp2 =
        Core::LinAlg::matrix_multiply(*dmatrix_, false, *invtrafo_, false, false, false, true);
    lindmatrix_ = temp1;
    dmatrix_ = temp2;
  }

  // **********************************************************************
  // Build Contact Stiffness #1
  // **********************************************************************
  // involving contributions of derivatives of D and M:
  //  Kc,1 = delta[ 0 -M(transpose) D] * LM

  // transform if necessary
  if (parallel_redistribution_status())
  {
    lindmatrix_ = Core::LinAlg::matrix_row_transform(*lindmatrix_, *non_redist_gsdofrowmap_);
    linmmatrix_ = Core::LinAlg::matrix_row_transform(*linmmatrix_, *non_redist_gtdofrowmap_);
  }

  // add to kteff
  Core::LinAlg::matrix_add(*lindmatrix_, false, 1.0, *kc_, 1.0);
  Core::LinAlg::matrix_add(*linmmatrix_, false, 1.0, *kc_, 1.0);

  // **********************************************************************
  // Build Contact Stiffness #2
  // **********************************************************************
  // involving contributions of derivatives of lagrange multipliers:
  //  Kc,2= [ 0 -M(transpose) D] * deltaLM

  // multiply Mortar matrices D and M with LinZ
  std::shared_ptr<Core::LinAlg::SparseMatrix> dtilde =
      Core::LinAlg::matrix_multiply(*dmatrix_, true, *linzmatrix_, false, false, false, true);
  std::shared_ptr<Core::LinAlg::SparseMatrix> mtilde =
      Core::LinAlg::matrix_multiply(*mmatrix_, true, *linzmatrix_, false, false, false, true);

  // transform if necessary
  if (parallel_redistribution_status())
  {
    dtilde = Core::LinAlg::matrix_row_transform(*dtilde, *non_redist_gsdofrowmap_);
    mtilde = Core::LinAlg::matrix_row_transform(*mtilde, *non_redist_gtdofrowmap_);
  }

  // add to kteff
  Core::LinAlg::matrix_add(*dtilde, false, 1.0, *kc_, 1.0);
  Core::LinAlg::matrix_add(*mtilde, false, -(1.0), *kc_, 1.0);

  // **********************************************************************
  // Build RHS
  // **********************************************************************
  // feff += -alphaf * fc,n - (1-alphaf) * fc,n+1,k
  {
    Core::LinAlg::Vector<double> fcmd(*gsdofrowmap_);
    dmatrix_->multiply(true, *z_, fcmd);
    Core::LinAlg::Vector<double> fcmdtemp(*problem_dofs());
    Core::LinAlg::export_to(fcmd, fcmdtemp);
    fc_->update(-(1.), fcmdtemp, 1.0);
  }

  {
    std::shared_ptr<Core::LinAlg::Vector<double>> fcmm =
        std::make_shared<Core::LinAlg::Vector<double>>(*gtdofrowmap_, true);
    mmatrix_->multiply(true, *z_, *fcmm);
    Core::LinAlg::Vector<double> fcmmtemp(*problem_dofs());
    Core::LinAlg::export_to(*fcmm, fcmmtemp);
    fc_->update(1, fcmmtemp, 1.0);
  }

  fc_->scale(-1.);
  kc_->complete();


  return;
}



/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Vector<double>> CONTACT::PenaltyStrategy::get_rhs_block_ptr(
    const CONTACT::VecBlockType& bt) const
{
  // if there are no active contact contributions
  if (!is_in_contact() && !was_in_contact() && !was_in_contact_last_time_step()) return nullptr;

  std::shared_ptr<const Core::LinAlg::Vector<double>> vec_ptr = nullptr;
  switch (bt)
  {
    case CONTACT::VecBlockType::displ:
    {
      vec_ptr = fc_;
      break;
    }
    case CONTACT::VecBlockType::constraint:
      return nullptr;
      break;
    default:
    {
      FOUR_C_THROW("Unknown Solid::VecBlockType!");
      break;
    }
  }

  return vec_ptr;
}


/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::evaluate_force_stiff(CONTACT::ParamsInterface& cparams)
{
  // call the evaluate force routine if not done before
  if (!evalForceCalled_) evaluate_force(cparams);

  return;
}

/*----------------------------------------------------------------------*
 | set force evaluation flag before evaluation step          farah 08/16|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::pre_evaluate(CONTACT::ParamsInterface& cparams)
{
  const Mortar::ActionType& act = cparams.get_action_type();

  switch (act)
  {
      // -------------------------------------------------------------------
      // reset force evaluation flag for predictor step
      // -------------------------------------------------------------------
    case Mortar::eval_force_stiff:
    {
      if (cparams.is_predictor()) evalForceCalled_ = false;
      break;
    }
    // -------------------------------------------------------------------
    // default
    // -------------------------------------------------------------------
    default:
    {
      // do nothing
      break;
    }
  }

  return;
}

/*----------------------------------------------------------------------*
 | set force evaluation flag after evaluation                farah 08/16|
 *----------------------------------------------------------------------*/
void CONTACT::PenaltyStrategy::post_evaluate(CONTACT::ParamsInterface& cparams)
{
  const Mortar::ActionType& act = cparams.get_action_type();

  switch (act)
  {
    // -------------------------------------------------------------------
    // set flag to false after force stiff evaluation
    // -------------------------------------------------------------------
    case Mortar::eval_force_stiff:
    {
      evalForceCalled_ = false;
      break;
    }
    // -------------------------------------------------------------------
    // set flag for force evaluation to true
    // -------------------------------------------------------------------
    case Mortar::eval_force:
    {
      evalForceCalled_ = true;
      break;
    }
    // -------------------------------------------------------------------
    // default
    // -------------------------------------------------------------------
    default:
    {
      // do nothing
      break;
    }
  }

  return;
}


/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<Core::LinAlg::SparseMatrix> CONTACT::PenaltyStrategy::get_matrix_block_ptr(
    const CONTACT::MatBlockType& bt, const CONTACT::ParamsInterface* cparams) const
{
  // if there are no active contact contributions
  if (!is_in_contact() && !was_in_contact() && !was_in_contact_last_time_step()) return nullptr;

  std::shared_ptr<Core::LinAlg::SparseMatrix> mat_ptr = nullptr;
  switch (bt)
  {
    case CONTACT::MatBlockType::displ_displ:
    {
      mat_ptr = kc_;
      break;
    }
    default:
    {
      FOUR_C_THROW("Unknown Solid::MatBlockType!");
      break;
    }
  }

  return mat_ptr;
}


/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Vector<double>> CONTACT::PenaltyStrategy::lagrange_multiplier_n(
    const bool& redist) const
{
  auto& dyn_params = Global::Problem::instance()->structural_dynamic_params();
  if (Teuchos::getIntegralValue<Solid::IntegrationStrategy>(dyn_params, "INT_STRATEGY") ==
      Solid::IntegrationStrategy::int_old)
    return CONTACT::AbstractStrategy::lagrange_multiplier_n(redist);
  else
    return nullptr;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Vector<double>>
CONTACT::PenaltyStrategy::lagrange_multiplier_np(const bool& redist) const
{
  auto& dyn_params = Global::Problem::instance()->structural_dynamic_params();
  if (Teuchos::getIntegralValue<Solid::IntegrationStrategy>(dyn_params, "INT_STRATEGY") ==
      Solid::IntegrationStrategy::int_old)
    return CONTACT::AbstractStrategy::lagrange_multiplier_np(redist);
  else
    return nullptr;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Vector<double>>
CONTACT::PenaltyStrategy::lagrange_multiplier_old() const
{
  auto& dyn_params = Global::Problem::instance()->structural_dynamic_params();
  if (Teuchos::getIntegralValue<Solid::IntegrationStrategy>(dyn_params, "INT_STRATEGY") ==
      Solid::IntegrationStrategy::int_old)
    return CONTACT::AbstractStrategy::lagrange_multiplier_old();
  else
    return nullptr;
}

/*----------------------------------------------------------------------*
 *----------------------------------------------------------------------*/
std::shared_ptr<const Core::LinAlg::Map> CONTACT::PenaltyStrategy::lm_dof_row_map_ptr(
    const bool& redist) const
{
  auto& dyn_params = Global::Problem::instance()->structural_dynamic_params();
  if (Teuchos::getIntegralValue<Solid::IntegrationStrategy>(dyn_params, "INT_STRATEGY") ==
      Solid::IntegrationStrategy::int_old)
    return CONTACT::AbstractStrategy::lm_dof_row_map_ptr(redist);
  else
    return nullptr;
}

FOUR_C_NAMESPACE_CLOSE
