// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_mat_elast_isomuscle_blemker.hpp"

#include "4C_global_data.hpp"
#include "4C_linalg_fixedsizematrix_tensor_products.hpp"
#include "4C_linalg_tensor_generators.hpp"
#include "4C_mat_elasthyper_service.hpp"
#include "4C_mat_muscle_utils.hpp"
#include "4C_mat_service.hpp"
#include "4C_material_parameter_base.hpp"

FOUR_C_NAMESPACE_OPEN


Mat::Elastic::PAR::IsoMuscleBlemker::IsoMuscleBlemker(
    const Core::Mat::PAR::Parameter::Data& matdata)
    : Parameter(matdata),
      G1_(matdata.parameters.get<double>("G1")),
      G2_(matdata.parameters.get<double>("G2")),
      P1_(matdata.parameters.get<double>("P1")),
      P2_(matdata.parameters.get<double>("P2")),
      sigma_max_(matdata.parameters.get<double>("SIGMAMAX")),
      lambda_ofl_(matdata.parameters.get<double>("LAMBDAOFL")),
      lambda_star_(matdata.parameters.get<double>("LAMBDASTAR")),
      alpha_(matdata.parameters.get<double>("ALPHA")),
      beta_(matdata.parameters.get<double>("BETA")),
      t_act_start_(matdata.parameters.get<double>("ACTSTARTTIME")),
      fiber_orientation_(
          matdata.parameters.get<Core::IO::InterpolatedInputField<Core::LinAlg::Tensor<double, 3>,
              Mat::FiberInterpolation>>("FIBER_ORIENTATION"))

{
}


Mat::Elastic::IsoMuscleBlemker::IsoMuscleBlemker(Mat::Elastic::PAR::IsoMuscleBlemker* params)
    : params_(params)

{
}

void Mat::Elastic::IsoMuscleBlemker::pack_summand(Core::Communication::PackBuffer& data) const {}

void Mat::Elastic::IsoMuscleBlemker::unpack_summand(Core::Communication::UnpackBuffer& buffer) {}

void Mat::Elastic::IsoMuscleBlemker::add_stress_aniso_modified(
    const Core::LinAlg::SymmetricTensor<double, 3, 3>& rcg,
    const Core::LinAlg::SymmetricTensor<double, 3, 3>& icg,
    Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3>& cmat,
    Core::LinAlg::SymmetricTensor<double, 3, 3>& stress, double I3, const int gp, const int eleGID,
    const EvaluationContext<3>& context)
{
  // volume ratio J and isochoric factor J^(-2/3)
  const double J = std::sqrt(I3);
  const double incJ = std::pow(J, -2.0 / 3.0);

  // modified right Cauchy-Green tensor
  const Core::LinAlg::SymmetricTensor<double, 3, 3> modC = incJ * rcg;

  // interpolate fiber orientation at current integration point
  const Core::LinAlg::Tensor<double, 3> orientation =
      params_->fiber_orientation_.interpolate(eleGID, context.xi->as_span());

  // structural tensor M, i.e. dyadic product of fibre directions
  const Core::LinAlg::SymmetricTensor<double, 3, 3> M = Core::LinAlg::self_dyadic(orientation);

  // modified invariants modI1 = tr(modC), modI4 = modC : M and modI5 = modC^2 : M
  const double modI1 = Core::LinAlg::trace(modC);
  const double modI4 = Core::LinAlg::ddot(modC, M);
  const double modI5 = Core::LinAlg::ddot(modC * modC, M);

  // compute time-dependent activation level
  const double& alpha = params_->alpha_;
  const double& beta = params_->beta_;
  const double& sigma_max = params_->sigma_max_;
  const double& t_act_start = params_->t_act_start_;
  const double& t_tot = *context.total_time;  // current simulation time
  const double sigma_max_ft = Mat::Utils::Muscle::evaluate_time_dependent_active_stress_tanh(
      sigma_max, alpha, beta, t_act_start, t_tot);

  // compute total fiber cauchy stress and derivative w.r.t. fibre stretch
  double sigma_fiber_total = 0.0;
  double deriv_sigma_fiber_total = 0.0;
  const double lambdaM = std::sqrt(modI4);  // fiber stretch
  evaluate_total_fiber_cauchy_stress_and_derivative(
      lambdaM, sigma_max_ft, sigma_fiber_total, deriv_sigma_fiber_total);

  // helper variables for computation of 2nd Piola Kirchhoff stress and elasticity tensor
  double H1 = (modI1 * modI4 - modI5) / (2.0 * lambdaM);
  // prevents singularities in cross-fiber-shear-free states
  if ((H1 - 1.0) < 1e-15) H1 = 1.0 + 1e-15;
  const double H2 = std::sqrt(H1 * H1 - 1.0);
  const double H3 = modI1 / (2.0 * lambdaM) - H1 / (2.0 * modI4);
  const double B2 = std::acosh(H1);

  // get material parameters
  const double& G1 = params_->G1_;
  const double& G2 = params_->G2_;

  // scalar prefactors, gamma_i = derivative of strain-energy function w.r.t. modified
  // invariant i; Psi_iso = W1(modI4, modI5) + W2(mod_I1, modI4, modI5) + W3(modI4)
  const double gamma1 = 2.0 * G2 * (B2 / H2) * lambdaM;
  const double gamma4_1 = -4.0 * G1 * modI5 / std::pow(modI4, 3.0);  // dW1/dI4
  const double gamma4_2 = 4.0 * G2 * (B2 / H2) * H3;                 // dW2/dI4
  const double gamma4_3 = sigma_fiber_total / modI4;                 // dW3/dI4
  const double gamma4 = gamma4_1 + gamma4_2 + gamma4_3;
  const double gamma5 = 2.0 * G1 / std::pow(modI4, 2.0) - 2.0 * G2 * (B2 / H2) / lambdaM;

  // second-order identity tensor
  const Core::LinAlg::SymmetricTensor<double, 3, 3> Id =
      Core::LinAlg::TensorGenerators::identity<double, 3, 3>;

  // dI5/dmodC = modC M + M modC
  const Core::LinAlg::SymmetricTensor<double, 3, 3> dI5dC =
      Core::LinAlg::assume_symmetry(modC * M + M * modC);

  // fictitious 2nd Piola-Kirchhoff stress tensor modS
  const Core::LinAlg::SymmetricTensor<double, 3, 3> modS =
      gamma1 * Id + gamma4 * M + gamma5 * dI5dC;

  // projection tensor P = II - 1/3 Cinv x C and its transpose P^T = II - 1/3 C x Cinv with the
  // symmetric fourth-order identity tensor II = Id o Id
  const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> II =
      Core::LinAlg::FourTensorOperations::holzapfel_product(Id);
  const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> P =
      II - 1.0 / 3.0 * Core::LinAlg::dyadic(icg, rcg);
  const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> PT =
      II - 1.0 / 3.0 * Core::LinAlg::dyadic(rcg, icg);

  // isochoric 2nd Piola-Kirchhoff stress S_iso = J^(-2/3) P : modS
  const Core::LinAlg::SymmetricTensor<double, 3, 3> S_iso = incJ * Core::LinAlg::ddot(P, modS);

  // update 2nd Piola-Kirchhoff tensor
  stress += S_iso;

  // scalar prefactors for computation of elasticity tensor
  const double delta1 =
      (2. * G2 * modI4) / (std::pow(H2, 2.)) - (2. * B2 * G2 * H1 * modI4) / (std::pow(H2, 3.));
  const double delta5 = (2. * B2 * G2) / (H2 * lambdaM) +
                        (4. * G2 * H3 * lambdaM) / (std::pow(H2, 2.)) -
                        (4. * B2 * G2 * H1 * H3 * lambdaM) / (std::pow(H2, 3.));
  const double delta7 =
      (24. * G1 * modI5) / (std::pow(modI4, 4.)) +
      (8. * G2 * std::pow(H3, 2.)) / (std::pow(H2, 2.)) +
      (2. * B2 * G2 * (3. * H1 - 2. * modI1 * lambdaM)) / (H2 * std::pow(modI4, 2.)) -
      (8. * B2 * G2 * std::pow(H3, 2.) * H1) / (std::pow(H2, 3.)) +
      2. * (-sigma_fiber_total / std::pow(modI4, 2.) +
               deriv_sigma_fiber_total / (2. * lambdaM * modI4));
  const double delta8 = (2. * B2 * G2 * H1) / (std::pow(H2, 3.)) - (2. * G2) / (std::pow(H2, 2.));
  const double delta10 =
      (2. * G2) / (std::pow(H2, 2) * modI4) - (2. * B2 * G2 * H1) / (modI4 * std::pow(H2, 3.));
  const double delta11 = (2. * B2 * G2) / (H2 * std::pow(modI4, 3. / 2.)) -
                         (8. * G1) / (std::pow(modI4, 3.)) -
                         (4. * G2 * H3) / (std::pow(H2, 2.) * lambdaM) +
                         (4. * B2 * G2 * H3 * H1) / (lambdaM * std::pow(H2, 3.));
  const double delta12 = (4. * G1) / (std::pow(modI4, 2.)) - (4. * B2 * G2) / (H2 * lambdaM);

  // precompute ddI5/dmodC^2 = Id o M + M o Id with (A o B)_ijkl = 1/2 (A_ik B_jl + A_il B_jk),
  // i.e., 1/2 of the symmetric Holzapfel product of Id and M
  const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> ddI5ddC =
      0.5 * Core::LinAlg::FourTensorOperations::symmetric_holzapfel_product(
                Core::LinAlg::get_full(Id), Core::LinAlg::get_full(M));

  // fictitious elasticity tensor, see Holzapfel (2000), p. 272
  const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> modcmat =
      std::pow(J, -4.0 / 3.0) *
      (delta1 * Core::LinAlg::dyadic(Id, Id) +
          delta5 * (Core::LinAlg::dyadic(Id, M) + Core::LinAlg::dyadic(M, Id)) +
          delta7 * Core::LinAlg::dyadic(M, M) +
          delta8 * (Core::LinAlg::dyadic(Id, dI5dC) + Core::LinAlg::dyadic(dI5dC, Id)) +
          delta10 * Core::LinAlg::dyadic(dI5dC, dI5dC) +
          delta11 * (Core::LinAlg::dyadic(M, dI5dC) + Core::LinAlg::dyadic(dI5dC, M)) +
          delta12 * ddI5ddC);

  // modified projection tensor Psl = Cinv o Cinv - 1/3 Cinv x Cinv, see Holzapfel (2000), Eq.
  // (6.170)
  const Core::LinAlg::SymmetricTensor<double, 3, 3, 3, 3> Psl =
      Core::LinAlg::FourTensorOperations::holzapfel_product(icg) -
      1.0 / 3.0 * Core::LinAlg::dyadic(icg, icg);

  // isochoric elasticity tensor, see Holzapfel (2000), Eq. (6.168):
  // cmat_iso = P : modcmat : P^T + 2/3 J^(-2/3) (modS : C) Psl - 2/3 (Cinv x S_iso + S_iso x Cinv)
  cmat += Core::LinAlg::assume_symmetry(Core::LinAlg::ddot(Core::LinAlg::ddot(P, modcmat), PT)) +
          2.0 / 3.0 * incJ * Core::LinAlg::ddot(modS, rcg) * Psl -
          2.0 / 3.0 * (Core::LinAlg::dyadic(icg, S_iso) + Core::LinAlg::dyadic(S_iso, icg));
}

void Mat::Elastic::IsoMuscleBlemker::evaluate_total_fiber_cauchy_stress_and_derivative(
    double lambdaM, double sigma_max_ft, double& sigma_fiber_total, double& deriv_sigma_fiber_total)
{
  // get active material parameters
  const double& sigma_max = params_->sigma_max_;
  const double& lambda_star = params_->lambda_star_;
  const double& lambda_ofl = params_->lambda_ofl_;
  const double& P1 = params_->P1_;
  const double& P2 = params_->P2_;

  // compute normalized passive fiber force and derivative w.r.t. fibre stretch
  double f_passive = Mat::Utils::Muscle::evaluate_passive_force_stretch_dependency_blemker(
      lambdaM, 1.0, lambda_star, P1, P2);
  double deriv_f_passive =
      Mat::Utils::Muscle::evaluate_derivative_passive_force_stretch_dependency_blemker(
          lambdaM, 1.0, lambda_star, P1, P2);

  // compute normalized normalized active fiber force and derivative w.r.t. fibre stretch
  double f_active =
      Mat::Utils::Muscle::evaluate_active_force_stretch_dependency_blemker(lambdaM, lambda_ofl);
  double deriv_f_active =
      Mat::Utils::Muscle::evaluate_derivative_active_force_stretch_dependency_blemker(
          lambdaM, lambda_ofl);

  sigma_fiber_total = (sigma_max * f_passive + sigma_max_ft * f_active) * lambdaM / lambda_ofl;
  deriv_sigma_fiber_total =
      (sigma_max * deriv_f_passive + sigma_max_ft * deriv_f_active) * lambdaM / lambda_ofl +
      sigma_fiber_total / lambdaM;
}
FOUR_C_NAMESPACE_CLOSE
