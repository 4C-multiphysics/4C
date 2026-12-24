// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_structure_new_monitor_dbc.hpp"

#include "4C_fem_condition.hpp"
#include "4C_fem_discretization.hpp"
#include "4C_fem_general_extract_values.hpp"
#include "4C_fem_geometry_element_volume.hpp"
#include "4C_global_data.hpp"
#include "4C_io.hpp"
#include "4C_io_csv_writer.hpp"
#include "4C_io_pstream.hpp"
#include "4C_io_yaml.hpp"
#include "4C_linalg_utils_sparse_algebra_manipulation.hpp"
#include "4C_structure_new_dbc.hpp"
#include "4C_structure_new_monitor_dbc_input.hpp"
#include "4C_structure_new_timint_basedataglobalstate.hpp"
#include "4C_structure_new_timint_basedataio.hpp"
#include "4C_structure_new_timint_basedataio_monitor_dbc.hpp"

#include <algorithm>
#include <ranges>
#include <string>
#include <vector>

FOUR_C_NAMESPACE_OPEN

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::init(const std::shared_ptr<Solid::TimeInt::BaseDataIO>& io_ptr,
    Core::FE::Discretization& discret, Solid::TimeInt::BaseDataGlobalState& gstate, Solid::Dbc& dbc)
{
  issetup_ = false;
  isinit_ = false;

  os_precision_ = io_ptr->get_monitor_dbc_params()->screen_precision();

  std::vector<const Core::Conditions::Condition*> tagged_conds;
  get_tagged_condition(tagged_conds, "Dirichlet", "monitor_reaction", discret);

  // There are no tagged conditions. This indicates that the reaction forces
  // shall not be monitored thus we can leave.
  isempty_ = (tagged_conds.size() == 0);
  if (isempty_)
  {
    isinit_ = true;
    return;
  }

  std::vector<std::shared_ptr<Core::Conditions::Condition>> rconds;
  rconds.reserve(tagged_conds.size());

  // copy the information of the tagged Dirichlet condition into a new
  // auxiliary "ReactionForce" condition and build the related geometry
  for (const Core::Conditions::Condition* tagged_cond : tagged_conds)
    rconds.push_back(create_reaction_force_condition(*tagged_cond));

  // Set the conditions in the discretization
  discret.replace_conditions("ReactionForce", rconds);

  // build geometry
  discret.fill_complete({
      .assign_degrees_of_freedom = false,
      .init_elements = false,
      .do_boundary_conditions = true,
  });

  discret_ptr_ = &discret;
  gstate_ptr_ = &gstate;
  dbc_ptr_ = &dbc;

  isinit_ = true;
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::get_tagged_condition(
    std::vector<const Core::Conditions::Condition*>& tagged_conds, const std::string& cond_name,
    const std::string& tag_name, const Core::FE::Discretization& discret) const
{
  tagged_conds.clear();

  std::vector<std::string> cond_names;
  std::vector<const Core::Conditions::Condition*> cond_vec;
  discret.get_condition(cond_name, cond_vec);

  for (auto& cond_ptr : cond_vec)
  {
    const auto& cptr = cond_ptr->parameters().get<std::string>("TAG");

    if (cptr == tag_name) tagged_conds.push_back(cond_ptr);
  }
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
int Solid::MonitorDbc::get_unique_id(int tagged_id, Core::Conditions::GeometryType gtype) const
{
  switch (gtype)
  {
    case Core::Conditions::geometry_type_point:
      return tagged_id + 100;
    case Core::Conditions::geometry_type_line:
      return tagged_id + 1000;
    case Core::Conditions::geometry_type_surface:
      return tagged_id + 10000;
    default:
      FOUR_C_THROW("Unsupported geometry type! (enum={})", gtype);
  }
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
std::shared_ptr<Core::Conditions::Condition> Solid::MonitorDbc::create_reaction_force_condition(
    const Core::Conditions::Condition& tagged_cond) const
{
  const std::string rcond_name =
      (tagged_cond.entity_type() == Core::Conditions::EntityType::node_set_name)
          ? tagged_cond.node_set_name()
          : std::to_string(1 + get_unique_id(tagged_cond.id(), tagged_cond.g_type()));
  auto rcond_parameters = Core::IO::InputParameterContainer();
  rcond_parameters.add("ONOFF", (tagged_cond.parameters().get<std::vector<int>>("ONOFF")));
  auto rcond_ptr =
      std::make_shared<Core::Conditions::Condition>(tagged_cond.id(), Core::Conditions::ElementTag,
          true, tagged_cond.g_type(), Core::Conditions::EntityType::node_set_name,
          *tagged_cond.get_nodes(), rcond_parameters, rcond_name);
  return rcond_ptr;
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::remap_reaction_maps()
{
  throw_if_not_init();
  throw_if_not_setup();

  if (isempty_) return;

  discret_ptr_->fill_complete({
      .assign_degrees_of_freedom = false,
      .init_elements = false,
      .do_boundary_conditions = true,
  });

  std::vector<const Core::Conditions::Condition*> rconds;
  discret_ptr_->get_condition("ReactionForce", rconds);
  rebuild_reaction_maps(rconds);
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::rebuild_reaction_maps(
    const std::vector<const Core::Conditions::Condition*>& rconds)
{
  react_maps_.clear();

  for (const auto& rcond_ptr : rconds)
  {
    const Core::Conditions::Condition& rcond = *rcond_ptr;
    auto ipair = react_maps_.insert(std::make_pair(rcond.node_set_name(),
        std::vector<std::shared_ptr<Core::LinAlg::Map>>(discret_ptr_->n_dim(), nullptr)));

    if (not ipair.second)
      FOUR_C_THROW("The reaction condition id #{} seems to be non-unique!", rcond.node_set_name());

    create_reaction_maps(*discret_ptr_, rcond, ipair.first->second);
  }
}

void Solid::MonitorDbc::read_restart_yaml_file(const Core::Conditions::Condition& rcond)
{
  const std::string full_restart_dirpath(
      Global::Problem::instance()->output_control_file()->restart_name());

  const std::string filename =
      full_restart_dirpath + "-" + rcond.node_set_name() + "_monitor_dbc.yaml";

  std::ifstream in(filename, std::ios::binary);
  if (!in)
  {
    FOUR_C_THROW("Could not open file {}", filename);
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string file_contents = ss.str();

  c4::csubstr yaml_view{file_contents.c_str(), file_contents.size()};

  dbc_monitor_yaml_file_trees_.emplace_back(ryml::parse_in_arena(yaml_view));

  ryml::NodeRef root = dbc_monitor_yaml_file_trees_.back().rootref();
  auto data_node = root["dbc monitor condition data"];

  std::vector<c4::yml::NodeRef> to_remove;

  for (auto child : data_node.children())
  {
    auto candidate = child["step"];
    if (!candidate.invalid())
    {
      // ensure scalar
      if (!candidate.is_map() && !candidate.is_seq())
      {
        int val = 0;
        if (candidate.deserialize(&val))
        {
          if (val > Global::Problem::instance()->restart())
          {
            to_remove.push_back(child);
          }
        }
      }
    }
  }

  for (auto id : std::ranges::reverse_view(to_remove))
  {
    data_node.remove_child(id);
  }
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::setup()
{
  throw_if_not_init();

  if (isempty_)
  {
    issetup_ = true;
    return;
  }

  const Teuchos::ParameterList& sublist_IO_monitor_structure_dbc =
      Global::Problem::instance()->io_params().sublist("MONITOR STRUCTURE DBC");
  file_type_ = sublist_IO_monitor_structure_dbc.get<IOMonitorStructureDBC::FileType>("FILE_TYPE");

  std::vector<const Core::Conditions::Condition*> rconds;
  discret_ptr_->get_condition("ReactionForce", rconds);
  rebuild_reaction_maps(rconds);
  for (const auto& rcond_ptr : rconds)
  {
    const Core::Conditions::Condition& rcond = *rcond_ptr;
    switch (file_type_)
    {
      case IOMonitorStructureDBC::FileType::csv:
      {
        const int csv_precision = 16;
        dbc_monitor_csvwriter_.emplace_back(
            std::make_unique<Core::IO::CsvWriter>(Core::IO::create_csv_writer(get_comm(),
                *Global::Problem::instance()->output_control_file(),
                rcond.node_set_name() + "_monitor_dbc", "step",
                {
                    {.name = "step", .type = Core::IO::CsvValueType::integer},
                    {.name = "time", .precision = 6},
                    {.name = "curr_area",
                        .type = Core::IO::CsvValueType::scientific,
                        .precision = csv_precision},
                    {.name = "f",
                        .num_components = 3,
                        .type = Core::IO::CsvValueType::scientific,
                        .precision = csv_precision},
                    {.name = "m",
                        .num_components = 3,
                        .type = Core::IO::CsvValueType::scientific,
                        .precision = csv_precision},
                    {.name = "ref_area",
                        .type = Core::IO::CsvValueType::scientific,
                        .precision = csv_precision},
                })));
        break;
      }
      case IOMonitorStructureDBC::FileType::yaml:
        // only write yaml on rank 0
        if (Core::Communication::my_mpi_rank(get_comm()) == 0)
        {
          // handle restart
          if (Global::Problem::instance()->restart())
          {
            read_restart_yaml_file(rcond);
          }
          else
          {
            // create new yaml tree
            dbc_monitor_yaml_file_trees_.emplace_back(Core::IO::init_yaml_tree_with_exceptions());
            ryml::NodeRef root = dbc_monitor_yaml_file_trees_.back().rootref();
            // make root node a map
            root.set_map();

            // write condition information node if requested (not necessary for restarts)
            if (sublist_IO_monitor_structure_dbc.get<bool>("WRITE_CONDITION_INFORMATION"))
            {
              auto information_node = root.append_child();
              information_node.set_key_serialized("dbc monitor condition");
              information_node.set_map();
              {
                auto node_gids = information_node.append_child();
                node_gids.set_key_serialized("node gids");
                node_gids.set_seq();
                const auto* node_ids = rcond_ptr->get_nodes();
                for (const auto node_id : *node_ids)
                {
                  node_gids.append_child().set_serialized(node_id);
                }
              }
            }

            // create data node
            auto data_node = root.append_child();
            data_node.set_key_serialized("dbc monitor condition data");
            data_node.set_seq();
          }
          break;
        }
    }
  }

  issetup_ = true;
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::create_reaction_maps(const Core::FE::Discretization& discret,
    const Core::Conditions::Condition& rcond,
    std::vector<std::shared_ptr<Core::LinAlg::Map>>& react_maps) const
{
  const auto onoff = rcond.parameters().get<std::vector<int>>("ONOFF");
  FOUR_C_ASSERT(onoff.size() >= react_maps.size(),
      "The ONOFF vector of the monitored Dirichlet condition provides fewer entries than there "
      "are spatial dimensions!");
  const auto* nids = rcond.get_nodes();
  std::vector<std::vector<int>> my_dofs(react_maps.size());
  int ndof = 0;
  for (int i : onoff) ndof += i;

  for (auto& my_dof : my_dofs) my_dof.reserve(nids->size() * ndof);

  MPI_Comm comm = discret.get_comm();
  for (int nid : *nids)
  {
    const int rlid = discret.node_row_map()->lid(nid);
    if (rlid == -1) continue;

    const Core::Nodes::Node* node = discret.l_row_node(rlid);

    for (unsigned i = 0; i < react_maps.size(); ++i)
      if (onoff[i] == 1) my_dofs[i].push_back(discret.dof(structural_dof_set_, node, i));
  }

  for (unsigned i = 0; i < react_maps.size(); ++i)
    react_maps[i] =
        std::make_shared<Core::LinAlg::Map>(-1, my_dofs[i].size(), my_dofs[i].data(), 0, comm);
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::execute(Core::IO::DiscretizationWriter& writer)
{
  throw_if_not_init();
  throw_if_not_setup();

  if (isempty_) return;

  std::vector<const Core::Conditions::Condition*> rconds;
  discret_ptr_->get_condition("ReactionForce", rconds);

  std::array<double, 2> area = {0.0, 0.0};
  double& area_ref = area[0];
  double& area_curr = area[1];
  Core::LinAlg::Matrix<3, 1> rforce_xyz(Core::LinAlg::Initialization::uninitialized);
  Core::LinAlg::Matrix<3, 1> rmoment_xyz(Core::LinAlg::Initialization::uninitialized);

  for (std::size_t condition_counter = 0; condition_counter < rconds.size(); ++condition_counter)
  {
    std::fill_n(area.data(), 2, 0.0);
    std::fill_n(rforce_xyz.data(), 3, 0.0);
    std::fill_n(rmoment_xyz.data(), 3, 0.0);

    const auto* const rcond_ptr = rconds[condition_counter];
    const std::string rcond_name = rcond_ptr->node_set_name();
    get_area(area.data(), rcond_ptr);

    get_reaction_force(rforce_xyz, react_maps_[rcond_name]);
    get_reaction_moment(rmoment_xyz, react_maps_[rcond_name], rcond_ptr);
    std::vector<double> rforce_vec(rforce_xyz.data(), rforce_xyz.data() + 3);
    std::vector<double> rmoment_vec(rmoment_xyz.data(), rmoment_xyz.data() + 3);

    switch (file_type_)
    {
      case IOMonitorStructureDBC::FileType::csv:
      {
        dbc_monitor_csvwriter_[condition_counter]->write_row({
            {"step", std::vector<std::int64_t>{gstate_ptr_->get_step_n()}},
            {"time", std::vector<double>{gstate_ptr_->get_time_n()}},
            {"ref_area", std::vector<double>{area_ref}},
            {"curr_area", std::vector<double>{area_curr}},
            {"f", rforce_vec},
            {"m", rmoment_vec},
        });

        break;
      }
      case IOMonitorStructureDBC::FileType::yaml:
      {
        if (Core::Communication::my_mpi_rank(get_comm()) != 0) continue;

        ryml::NodeRef root = dbc_monitor_yaml_file_trees_[condition_counter].rootref();

        auto data_node = root["dbc monitor condition data"];

        auto current_entry = data_node.append_child();
        current_entry.set_map();

        current_entry["step"].set_serialized(gstate_ptr_->get_step_n());
        current_entry["time"].set_serialized(gstate_ptr_->get_time_n());
        current_entry["f"].set_serialized(rforce_vec);
        current_entry["m"].set_serialized(rmoment_vec);
        current_entry["curr_area"].set_serialized(area_curr);
        current_entry["ref_area"].set_serialized(area_ref);

        std::string file_name = Global::Problem::instance()->output_control_file()->file_name() +
                                "-" + rcond_ptr->node_set_name() + "_monitor_dbc.yaml";

        std::ofstream output_filestream(file_name, std::ios::out);
        if (!output_filestream.is_open())
        {
          FOUR_C_THROW("Failed to open file for writing");
        }

        output_filestream << dbc_monitor_yaml_file_trees_[condition_counter];

        break;
      }
    }

    write_results_to_screen(*rcond_ptr, rforce_xyz, rmoment_xyz, area_ref, area_curr);
  }
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::write_results_to_screen(const Core::Conditions::Condition& rcond,
    const Core::LinAlg::Matrix<3, 1>& rforce, const Core::LinAlg::Matrix<3, 1>& rmoment,
    const double& area_ref, const double& area_curr) const
{
  if (Core::Communication::my_mpi_rank(get_comm()) != 0) return;

  Core::IO::cout << "\n\n--- Monitor Dirichlet boundary condition " << rcond.node_set_name()
                 << " \n";
  write_condition_header(Core::IO::cout.os(), OS_WIDTH);
  write_column_header(Core::IO::cout.os(), OS_WIDTH);
  write_results(Core::IO::cout.os(), OS_WIDTH, os_precision_, gstate_ptr_->get_step_n(),
      gstate_ptr_->get_time_n(), rforce, rmoment, area_ref, area_curr);
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::write_condition_header(
    std::ostream& os, const int col_width, const Core::Conditions::Condition* cond) const
{
  if (cond)
  {
    cond->print(os);
    os << "\n\n";
  }
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::write_column_header(std::ostream& os, const int col_width) const
{
  os << std::setw(col_width) << "step" << std::setw(col_width) << "time" << std::setw(col_width)
     << "ref_area" << std::setw(col_width) << "curr_area" << std::setw(col_width) << "f_x"
     << std::setw(col_width) << "f_y" << std::setw(col_width) << "f_z" << std::setw(col_width)
     << "m_x" << std::setw(col_width) << "m_y" << std::setw(col_width) << "m_z\n";
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::write_results(std::ostream& os, const int col_width, const int precision,
    const unsigned step, const double time, const Core::LinAlg::Matrix<3, 1>& rforce,
    const Core::LinAlg::Matrix<3, 1>& rmoment, const double& area_ref,
    const double& area_curr) const
{
  os << std::setw(col_width) << step << std::setprecision(precision);
  os << std::setw(col_width) << std::scientific << time << std::setw(col_width) << std::scientific
     << area_ref << std::setw(col_width) << std::scientific << area_curr;

  for (unsigned i = 0; i < 3; ++i) os << std::setw(col_width) << std::scientific << rforce(i, 0);
  for (unsigned i = 0; i < 3; ++i) os << std::setw(col_width) << std::scientific << rmoment(i, 0);

  os << "\n";
  os << std::flush;
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
MPI_Comm Solid::MonitorDbc::get_comm() const { return discret_ptr_->get_comm(); }

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::get_area(double area[], const Core::Conditions::Condition* rcond) const
{
  // no area for point DBCs
  if (rcond->g_type() == Core::Conditions::geometry_type_point)
  {
    std::fill(area, area + 2, 0.0);
    return;
  }

  const Core::FE::Discretization& discret =
      dynamic_cast<const Core::FE::Discretization&>(*discret_ptr_);

  enum AreaType : int
  {
    ref = 0,
    curr = 1
  };
  std::array<double, 2> larea = {0.0, 0.0};
  Core::LinAlg::SerialDenseMatrix xyze_ref;
  Core::LinAlg::SerialDenseMatrix xyze_curr;

  const std::map<int, std::shared_ptr<Core::Elements::Element>>& celes = rcond->geometry();
  std::shared_ptr<const Core::LinAlg::Vector<double>> dispn = gstate_ptr_->get_dis_np();
  Core::LinAlg::Vector<double> dispn_col(*discret.dof_col_map(structural_dof_set_), true);
  Core::LinAlg::export_to(*dispn, dispn_col);

  for (auto& cele_pair : celes)
  {
    const Core::Elements::Element* cele = cele_pair.second.get();
    const Core::Elements::FaceElement* fele =
        dynamic_cast<const Core::Elements::FaceElement*>(cele);
    if (!fele) FOUR_C_THROW("No face element!");

    if (!fele->parent_element() or
        fele->parent_element()->owner() != Core::Communication::my_mpi_rank(discret.get_comm()))
      continue;

    const Core::Nodes::Node* const* fnodes = fele->nodes();
    const unsigned num_fnodes = fele->num_node();
    std::vector<int> fele_dofs;
    fele_dofs.reserve(num_fnodes * 3);

    for (unsigned i = 0; i < num_fnodes; ++i)
      discret.dof(structural_dof_set_, fele, fnodes[i], fele_dofs);

    std::vector<double> mydispn = Core::FE::extract_values(dispn_col, fele_dofs);

    xyze_ref.reshape(3, num_fnodes);
    xyze_curr.reshape(3, num_fnodes);

    for (unsigned i = 0; i < num_fnodes; ++i)
    {
      const Core::Nodes::Node& fnode = *fnodes[i];
      std::copy(fnode.x().data(), fnode.x().data() + fnode.n_dim(), &xyze_ref(0, i));
      std::copy(fnode.x().data(), fnode.x().data() + fnode.n_dim(), &xyze_curr(0, i));

      std::vector<int> ndofs;
      discret.dof(structural_dof_set_, &fnode, ndofs);

      for (unsigned d = 0; d < ndofs.size(); ++d)
      {
        const int ndof = ndofs[d];

        size_t fedof_count = 0;
        for (auto cit = fele_dofs.cbegin(); cit != fele_dofs.cend(); ++cit, ++fedof_count)
        {
          if (*cit == ndof) break;
        }

        if (fedof_count == fele_dofs.size())
          FOUR_C_THROW(
              "Couln't find the face element dof corresponding to the "
              "current node!");

        xyze_curr(d, i) += mydispn[fedof_count];
      }
    }

    larea[AreaType::ref] += Core::Geo::element_volume(fele->shape(), xyze_ref);
    larea[AreaType::curr] += Core::Geo::element_volume(fele->shape(), xyze_curr);
  }

  std::array<double, 2> garea = Core::Communication::sum_all(larea, discret.get_comm());
  std::ranges::copy(garea, area);
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::get_reaction_force(Core::LinAlg::Matrix<3, 1>& rforce_xyz,
    const std::vector<std::shared_ptr<Core::LinAlg::Map>>& react_maps) const
{
  Core::LinAlg::Vector<double> complete_freact(*gstate_ptr_->get_freact_np());
  dbc_ptr_->rotate_global_to_local(complete_freact);

  Core::LinAlg::Matrix<3, 1> lrforce_xyz(Core::LinAlg::Initialization::zero);
  for (unsigned d = 0; d < react_maps.size(); ++d)
  {
    std::shared_ptr<Core::LinAlg::Vector<double>> partial_freact_ptr =
        Core::LinAlg::extract_my_vector(complete_freact, *(react_maps[d]));

    double& lrforce_comp = lrforce_xyz(d, 0);
    const double* vals = partial_freact_ptr->get_values();
    for (int i = 0; i < react_maps[d]->num_my_elements(); ++i) lrforce_comp += vals[i];
  }

  rforce_xyz = Core::Communication::sum_all(lrforce_xyz, discret_ptr_->get_comm());
}

/*----------------------------------------------------------------------------*
 *----------------------------------------------------------------------------*/
void Solid::MonitorDbc::get_reaction_moment(Core::LinAlg::Matrix<3, 1>& rmoment_xyz,
    const std::vector<std::shared_ptr<Core::LinAlg::Map>>& react_maps,
    const Core::Conditions::Condition* rcond) const
{
  std::shared_ptr<const Core::LinAlg::Vector<double>> dispn = gstate_ptr_->get_dis_np();

  Core::LinAlg::Vector<double> complete_freact(*gstate_ptr_->get_freact_np());
  dbc_ptr_->rotate_global_to_local(complete_freact);

  Core::LinAlg::Matrix<3, 1> lrmoment_xyz(Core::LinAlg::Initialization::zero);
  Core::LinAlg::Matrix<3, 1> node_reaction_force(Core::LinAlg::Initialization::zero);
  Core::LinAlg::Matrix<3, 1> node_position(Core::LinAlg::Initialization::zero);
  Core::LinAlg::Matrix<3, 1> node_reaction_moment(Core::LinAlg::Initialization::zero);
  std::vector<int> node_gid(react_maps.size());

  const auto onoff = rcond->parameters().get<std::vector<int>>("ONOFF");
  const std::vector<int>* nids = rcond->get_nodes();

  for (int nid : *nids)
  {
    // Check if the node of the boundary condition is owned by this rank.
    const int rlid = discret_ptr_->node_row_map()->lid(nid);
    if (rlid == -1) continue;

    const Core::Nodes::Node* node = discret_ptr_->l_row_node(rlid);

    for (unsigned i = 0; i < react_maps.size(); ++i)
      node_gid[i] = discret_ptr_->dof(structural_dof_set_, node, i);

    std::vector<double> mydisp = Core::FE::extract_values(*dispn, node_gid);
    for (unsigned i = 0; i < react_maps.size(); ++i) node_position(i) = node->x()[i] + mydisp[i];

    // Get the reaction force at this node. This force will only contain non-zero values at the DOFs
    // where the DBC is active.
    node_reaction_force.put_scalar(0.0);
    for (unsigned i = 0; i < react_maps.size(); ++i)
    {
      if (onoff[i] == 1)
      {
        const int lid = complete_freact.get_map().lid(node_gid[i]);
        if (lid < 0)
          FOUR_C_THROW("Proc {}: Cannot find gid={} in Core::LinAlg::Vector<double>",
              Core::Communication::my_mpi_rank(complete_freact.get_comm()), node_gid[i]);
        node_reaction_force(i) = complete_freact.local_values_as_span()[lid];
      }
    }

    // Add the moment contribution w.r.t the origin of this reaction force.
    node_reaction_moment.cross_product(node_position, node_reaction_force);
    lrmoment_xyz += node_reaction_moment;
  }

  rmoment_xyz = Core::Communication::sum_all(lrmoment_xyz, discret_ptr_->get_comm());
}

FOUR_C_NAMESPACE_CLOSE
