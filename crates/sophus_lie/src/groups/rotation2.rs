use core::{
    borrow::Borrow,
    marker::PhantomData,
};

use sophus_autodiff::{
    linalg::{
        EPS_F64,
        VecF64,
    },
    manifold::IsTangent,
    params::{
        HasParams,
        IsParamsImpl,
    },
};

use crate::{
    EmptySliceError,
    HasAverage,
    HasDisambiguate,
    IsLieFactorGroupImpl,
    IsLieGroupImpl,
    IsRealLieFactorGroupImpl,
    IsRealLieGroupImpl,
    complex::ComplexImpl,
    lie_group::LieGroup,
    prelude::*,
};
extern crate alloc;

/// 2d rotations - element of the Special Orthogonal group SO(2)
///
/// ## Generic parameters
///
///  * BATCH
///     - batch dimension. If S is f64 or [sophus_autodiff::dual::DualScalar] then BATCH=1.
///  * DM, DN
///     - DM x DN is the static shape of the Jacobian to be computed if S == DualScalar<DM,DN>. If S
///       == f64, then DM==0, DN==0.
///
/// ## Overview
///
/// * **Tangent space**: 1 DoF - **angular** rate `ϑ`
/// * **Internal parameters**:  2 – **[RE(z), IM(z)]**, unit complex number `z` (|z| = 1).
/// * **Action space:** 2 (SO(2) acts on 2-d points)
/// * **Matrix size:** 2 (represented as 2 × 2 matrices)
///
/// ### Group structure
///
/// The group of 2d rotations is represented by unit complex. The corresponding *matrix
/// representation* is
/// ```ascii
///        /                  \     /                  \
///        |  RE(z)    -IM(z) |     | cos(ϑ)   -sin(ϑ) |
/// R : =  |                  |  =  |                  |
///        |  IM(z)     RE(z) |     | sin(ϑ)    cos(ϑ) |
///        \                  /     \                  /
/// ```
/// z being a unit complex number, and ϑ the rotation angle.
///
///
/// The *group operation* is complex multiplication:
/// ```ascii
/// zₗ ⊗ zᵣ =  (RE(zₗ)·RE(zᵣ) - IM(zₗ)·IM(zᵣ);  RE(zₗ)·IM(zᵣ) + IM(zₗ)·RE(zᵣ))
/// ```
/// In rotation matrix form, the group operation is defined as:
///
/// ```ascii
/// Rₗ ⊗ Rᵣ =  Rₗ·Rᵣ
/// ```
///
/// The inverse of a rotation is given by the complex conjugate:
/// ```ascii
/// q⁻¹ =  RE(q) - IM(q)
/// ```
/// In matrix form, the inverse of a rotation is given by the transpose:
/// ```ascii
/// R⁻¹ = Rᵀ
/// ```
///
/// ### Lie group properties
///
/// The tangent space of the 32 rotation group is the space of 1d rotational velocities.
/// Alternatively, it can be understood in the rotation angle `ϑ` around the z-axis in the 2d plane.
///
/// Tangent vectors are mapped to the Lie algebra matrix representation via the *hat* operator:
///
/// ```ascii
///        -----------
///        |  0 | -ϑ |
/// ϑ^  =  -----------
///        |  ϑ |  0 |
///        -----------
/// ```
///
/// The *exponential map*: ``exp: ℝ -> SO(2)`` from rotational velocities to 2d rotations:
///
/// ```ascii
/// exp(x) = ( cos(ϑ), sin(ϑ) )
/// ```
///
/// The logarithm map: ``log: SO(2) -> ℝ, log(z) = atan2(IM(z), RE(z))``.
///
/// Unlike most Lie groups, 2d rotations commute: `zₗ ⊗ zᵣ = zᵣ ⊗ zₗ`. Hence the *group
/// adjoint* is trivial:
/// ```ascii
/// Adj(ϑ) = 1 · ϑ = ϑ
/// ```
/// as well as the *Lie algebra adjoint*:
/// ```ascii
/// ad(ϑ) = 0 · ϑ = 0
/// ```
pub type Rotation2<S, const B: usize, const DM: usize, const DN: usize> =
    LieGroup<S, 1, 2, 2, 2, B, DM, DN, Rotation2Impl<S, B, DM, DN>>;

/// 2d rotation with f64 scalar type - element of the Special Orthogonal group SO(2)
///
/// See [Rotation2] for details.a
pub type Rotation2F64 = Rotation2<f64, 1, 0, 0>;

/// 2d rotation implementation.
///
/// See [Rotation2] for details.
#[derive(Debug, Copy, Clone, Default)]
pub struct Rotation2Impl<
    S: IsScalar<BATCH, DM, DN>,
    const BATCH: usize,
    const DM: usize,
    const DN: usize,
> {
    phanton: PhantomData<S>,
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    Rotation2Impl<S, BATCH, DM, DN>
{
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    HasDisambiguate<S, 2, BATCH, DM, DN> for Rotation2Impl<S, BATCH, DM, DN>
{
}
impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    IsParamsImpl<S, 2, BATCH, DM, DN> for Rotation2Impl<S, BATCH, DM, DN>
{
    fn params_examples() -> alloc::vec::Vec<S::Vector<2>> {
        let mut params = alloc::vec![];
        for i in 0..10 {
            let angle = S::from_f64(i as f64 * core::f64::consts::PI / 5.0);
            params.push(
                *Rotation2::<S, BATCH, DM, DN>::exp(S::Vector::<1>::from_array([angle])).params(),
            );
        }
        params
    }

    fn invalid_params_examples() -> alloc::vec::Vec<S::Vector<2>> {
        alloc::vec![
            S::Vector::<2>::from_array([S::from_f64(0.0), S::from_f64(0.0)]),
            S::Vector::<2>::from_array([S::from_f64(0.5), S::from_f64(0.5)]),
            S::Vector::<2>::from_array([S::from_f64(0.5), S::from_f64(-0.5)]),
        ]
    }

    fn are_params_valid(params: S::Vector<2>) -> S::Mask {
        let norm = params.borrow().norm();
        (norm - S::from_f64(1.0))
            .abs()
            .less_equal(&S::from_f64(EPS_F64))
    }
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    IsTangent<S, 1, BATCH, DM, DN> for Rotation2Impl<S, BATCH, DM, DN>
{
    fn tangent_examples() -> alloc::vec::Vec<S::Vector<1>> {
        alloc::vec![
            S::Vector::<1>::from_array([S::from_f64(0.0)]),
            S::Vector::<1>::from_array([S::from_f64(0.0005)]),
            S::Vector::<1>::from_array([S::from_f64(1.0)]),
            S::Vector::<1>::from_array([S::from_f64(-1.0)]),
            S::Vector::<1>::from_array([S::from_f64(0.5)]),
            S::Vector::<1>::from_array([S::from_f64(-0.4)]),
        ]
    }
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    crate::IsLieGroupImpl<S, 1, 2, 2, 2, BATCH, DM, DN> for Rotation2Impl<S, BATCH, DM, DN>
{
    type GenG<S2: IsScalar<BATCH, DM, DN>> = Rotation2Impl<S2, BATCH, DM, DN>;
    type RealG = Rotation2Impl<S::RealScalar, BATCH, 0, 0>;
    type DualG<const M: usize, const N: usize> = Rotation2Impl<S::DualScalar<M, N>, BATCH, M, N>;

    const IS_ORIGIN_PRESERVING: bool = true;
    const IS_AXIS_DIRECTION_PRESERVING: bool = false;
    const IS_DIRECTION_VECTOR_PRESERVING: bool = false;
    const IS_SHAPE_PRESERVING: bool = true;
    const IS_DISTANCE_PRESERVING: bool = true;
    const IS_PARALLEL_LINE_PRESERVING: bool = true;

    fn identity_params() -> S::Vector<2> {
        ComplexImpl::<S, BATCH, DM, DN>::one()
    }

    fn adj(_params: &S::Vector<2>) -> S::Matrix<1, 1> {
        S::Matrix::<1, 1>::identity()
    }

    fn ad(_tangent: S::Vector<1>) -> S::Matrix<1, 1> {
        S::Matrix::zeros()
    }

    fn exp(omega: S::Vector<1>) -> S::Vector<2> {
        // angle to complex number
        let angle = omega.elem(0);
        let cos = angle.cos();
        let sin = angle.sin();
        S::Vector::<2>::from_array([cos, sin])
    }

    fn log(params: &S::Vector<2>) -> S::Vector<1> {
        // complex number to angle
        let angle = params.elem(1).atan2(params.elem(0));
        S::Vector::<1>::from_array([angle])
    }

    fn hat(omega: S::Vector<1>) -> S::Matrix<2, 2> {
        let angle = omega.elem(0);
        S::Matrix::<2, 2>::from_array2([[S::zeros(), -angle], [angle, S::zeros()]])
    }

    fn vee(hat: S::Matrix<2, 2>) -> S::Vector<1> {
        let angle = hat.elem([1, 0]);
        S::Vector::<1>::from_array([angle])
    }

    fn group_mul(params1: &S::Vector<2>, params2: S::Vector<2>) -> S::Vector<2> {
        ComplexImpl::<S, BATCH, DM, DN>::mult(params1, params2)
    }

    fn inverse(params: &S::Vector<2>) -> S::Vector<2> {
        ComplexImpl::<S, BATCH, DM, DN>::conjugate(params)
    }

    fn transform(params: &S::Vector<2>, point: S::Vector<2>) -> S::Vector<2> {
        Self::matrix(params) * point
    }

    fn to_ambient(params: S::Vector<2>) -> S::Vector<2> {
        params
    }

    fn compact(params: &S::Vector<2>) -> S::Matrix<2, 2> {
        Self::matrix(params)
    }

    fn matrix(params: &S::Vector<2>) -> S::Matrix<2, 2> {
        // rotation matrix
        let cos = params.elem(0);
        let sin = params.elem(1);
        S::Matrix::<2, 2>::from_array2([[cos, -sin], [sin, cos]])
    }
}

impl<S: IsRealScalar<BATCH>, const BATCH: usize> IsRealLieGroupImpl<S, 1, 2, 2, 2, BATCH>
    for Rotation2Impl<S, BATCH, 0, 0>
{
    fn dx_exp_x_at_0() -> S::Matrix<2, 1> {
        S::Matrix::from_real_scalar_array2([[S::RealScalar::zeros()], [S::RealScalar::ones()]])
    }

    fn dx_exp_x_times_point_at_0(point: S::Vector<2>) -> S::Matrix<2, 1> {
        S::Matrix::from_array2([[-point.elem(1)], [point.elem(0)]])
    }

    fn dx_exp(tangent: S::Vector<1>) -> S::Matrix<2, 1> {
        let theta = tangent.elem(0);
        S::Matrix::<2, 1>::from_array2([[-theta.sin()], [theta.cos()]])
    }

    fn da_a_mul_b(_a: S::Vector<2>, b: S::Vector<2>) -> S::Matrix<2, 2> {
        Self::matrix(&b)
    }

    fn db_a_mul_b(a: S::Vector<2>, _b: S::Vector<2>) -> S::Matrix<2, 2> {
        Self::matrix(&a)
    }

    fn has_shortest_path_ambiguity(params: &S::Vector<2>) -> S::Mask {
        (Self::log(params).elem(0).abs() - S::from_f64(core::f64::consts::PI))
            .abs()
            .less_equal(&S::from_f64(EPS_F64))
    }

    fn dparams_matrix(_params: &<S>::Vector<2>, col_idx: usize) -> <S>::Matrix<2, 2> {
        match col_idx {
            0 => S::Matrix::identity(),
            1 => S::Matrix::from_f64_array2([[0.0, -1.0], [1.0, 0.0]]),
            _ => panic!("Invalid column index: {}", col_idx),
        }
    }

    fn left_jacobian(_tangent: S::Vector<1>) -> S::Matrix<1, 1> {
        S::Matrix::identity()
    }

    fn inv_left_jacobian(_tangent: S::Vector<1>) -> <S>::Matrix<1, 1> {
        S::Matrix::identity()
    }
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    Rotation2<S, BATCH, DM, DN>
{
    /// Rotate by angle
    pub fn rot<U>(theta: U) -> Self
    where
        U: Borrow<S>,
    {
        let theta: &S = theta.borrow();
        Rotation2::exp(S::Vector::<1>::from_array([*theta]))
    }
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    IsLieFactorGroupImpl<S, 1, 2, 2, BATCH, DM, DN> for Rotation2Impl<S, BATCH, DM, DN>
{
    type GenFactorG<S2: IsScalar<BATCH, M, N>, const M: usize, const N: usize> =
        Rotation2Impl<S2, BATCH, M, N>;
    type RealFactorG = Rotation2Impl<S::RealScalar, BATCH, 0, 0>;
    type DualFactorG<const M: usize, const N: usize> =
        Rotation2Impl<S::DualScalar<M, N>, BATCH, M, N>;

    fn mat_v(v: S::Vector<1>) -> S::Matrix<2, 2> {
        let theta = v.elem(0);
        let abs_theta = theta.abs();

        let near_zero = abs_theta.less_equal(&S::from_f64(EPS_F64));

        let theta_sq = theta * theta;
        let sin_theta_by_theta = (S::from_f64(1.0) - S::from_f64(1.0 / 6.0) * theta_sq)
            .select(&near_zero, theta.sin() / theta);
        // 1 - cos(θ)  =  2·sin²(θ/2)
        let sin_halftheta = (S::from_f64(0.5) * theta).sin();
        let one_minus_cos_theta_by_theta: S =
            (S::from_f64(0.5) * theta - S::from_f64(1.0 / 24.0) * theta * theta_sq).select(
                &near_zero,
                S::from_f64(2.0) * sin_halftheta * sin_halftheta / theta,
            );

        S::Matrix::<2, 2>::from_array2([
            [sin_theta_by_theta, -one_minus_cos_theta_by_theta],
            [one_minus_cos_theta_by_theta, sin_theta_by_theta],
        ])
    }

    fn mat_v_inverse(tangent: S::Vector<1>) -> S::Matrix<2, 2> {
        let theta = tangent.elem(0);
        let theta_sq = theta * theta;
        let halftheta = S::from_f64(0.5) * theta;

        let near_zero = theta_sq.less_equal(&S::from_f64(EPS_F64));

        let halftheta_by_tan_of_halftheta = (S::from_f64(1.0) - S::from_f64(1.0 / 12.0) * theta_sq)
            .select(&near_zero, halftheta * halftheta.cos() / halftheta.sin());

        S::Matrix::<2, 2>::from_array2([
            [halftheta_by_tan_of_halftheta, halftheta],
            [-halftheta, halftheta_by_tan_of_halftheta],
        ])
    }

    fn adj_of_translation(_params: &S::Vector<2>, point: S::Vector<2>) -> S::Matrix<2, 1> {
        S::Matrix::<2, 1>::from_array2([[point.elem(1)], [-point.elem(0)]])
    }

    fn ad_of_translation(point: S::Vector<2>) -> S::Matrix<2, 1> {
        S::Matrix::<2, 1>::from_array2([[point.elem(1)], [-point.elem(0)]])
    }
}

impl<S: IsRealScalar<BATCH>, const BATCH: usize> IsRealLieFactorGroupImpl<S, 1, 2, 2, BATCH>
    for Rotation2Impl<S, BATCH, 0, 0>
{
    fn dx_mat_v(tangent: S::Vector<1>) -> [S::Matrix<2, 2>; 1] {
        let theta = tangent.elem(0);
        let theta_sq = theta * theta;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        let near_zero = theta_sq.abs().less_equal(&S::from_f64(EPS_F64));

        let m00 = (S::from_f64(-1.0 / 3.0) * theta + S::from_f64(1.0 / 30.0) * theta * theta_sq)
            .select(&near_zero, (theta * cos_theta - sin_theta) / theta_sq);
        // 1 - cos(θ) - θ·sin(θ)  =  2·sin(θ/2)·(sin(θ/2) - θ·cos(θ/2))
        let halftheta = S::from_f64(0.5) * theta;
        let sin_halftheta = halftheta.sin();
        let m01 = (-S::from_f64(0.5) + S::from_f64(0.125) * theta_sq).select(
            &near_zero,
            S::from_f64(2.0) * sin_halftheta * (sin_halftheta - theta * halftheta.cos()) / theta_sq,
        );

        [S::Matrix::<2, 2>::from_array2([[m00, m01], [-m01, m00]])]
    }

    fn dparams_matrix_times_point(_params: &S::Vector<2>, point: S::Vector<2>) -> S::Matrix<2, 2> {
        let px = point.elem(0);
        let py = point.elem(1);
        S::Matrix::from_array2([[px, -py], [py, px]])
    }

    fn dx_mat_v_inverse(tangent: S::Vector<1>) -> [S::Matrix<2, 2>; 1] {
        let theta = tangent.elem(0);
        let theta_sq = theta * theta;

        let near_zero = theta_sq.less_equal(&S::from_f64(EPS_F64));

        // cos(θ) - 1  =  -2·sin²(θ/2)
        let sin_halftheta = (S::from_f64(0.5) * theta).sin();
        let c = (S::from_f64(-1.0 / 6.0) * theta - S::from_f64(1.0 / 180.0) * theta * theta_sq)
            .select(
                &near_zero,
                (theta.sin() - theta) / (S::from_f64(4.0) * sin_halftheta * sin_halftheta),
            );

        [S::Matrix::<2, 2>::from_array2([
            [c, S::from_f64(0.5)],
            [-S::from_f64(0.5), c],
        ])]
    }

    fn left_jacobian_of_translation(alpha: S::Vector<1>, upsilon: S::Vector<2>) -> S::Matrix<2, 1> {
        let theta = alpha.elem(0);
        let theta_sq = theta * theta;
        let x = upsilon.elem(0);
        let y = upsilon.elem(1);
        let sin_t = theta.sin();
        let two = S::from_f64(2.0);
        let half = S::from_f64(0.5);
        let sixth = S::from_f64(1.0 / 6.0);
        let twenty_fourth = S::from_f64(1.0 / 24.0);
        let near_zero = theta_sq.less_equal(&S::from_f64(EPS_F64));

        let term0 = (theta * sixth).select(&near_zero, (theta - sin_t) / theta_sq);
        // θ² + 2·cos(θ) - 2  =  θ² - (2·sin(θ/2))²
        let two_sin_half_t = two * (half * theta).sin();
        let term1 = (theta_sq * twenty_fourth).select(
            &near_zero,
            (theta - two_sin_half_t) * (theta + two_sin_half_t) / (two * theta_sq),
        );

        S::Matrix::<2, 1>::from_array2([
            [y * half + x * term0 - y * term1],
            [-x * half + x * term1 + y * term0],
        ])
    }
}

impl From<nalgebra::UnitComplex<f64>> for Rotation2F64 {
    fn from(unit_complex: nalgebra::UnitComplex<f64>) -> Self {
        Self::from_params(VecF64::from_array([unit_complex.re, unit_complex.im]))
    }
}

impl From<Rotation2F64> for nalgebra::UnitComplex<f64> {
    fn from(rotation: Rotation2F64) -> Self {
        let params = rotation.params();
        nalgebra::Unit::new_normalize(nalgebra::Complex::new(params[0], params[1]))
    }
}

impl<S: IsSingleScalar<DM, DN> + PartialOrd, const DM: usize, const DN: usize>
    HasAverage<S, 1, 2, 2, 2, DM, DN> for Rotation2<S, 1, DM, DN>
{
    /// Closed form average for the Rotation2 group.
    fn average(
        parent_from_body_transforms: &[Rotation2<S, 1, DM, DN>],
    ) -> Result<Self, EmptySliceError> {
        if parent_from_body_transforms.is_empty() {
            return Err(EmptySliceError);
        }
        let parent_from_body0 = parent_from_body_transforms[0];
        let w = S::from_f64(1.0 / parent_from_body_transforms.len() as f64);

        let mut average_tangent = S::Vector::zeros();

        for parent_from_body in parent_from_body_transforms {
            average_tangent = average_tangent
                + (parent_from_body0.inverse() * parent_from_body)
                    .log()
                    .scaled(w);
        }

        Ok(parent_from_body0 * LieGroup::exp(average_tangent))
    }
}

#[test]
fn rotation2_prop_tests() {
    #[cfg(feature = "simd")]
    use sophus_autodiff::dual::DualBatchScalar;
    use sophus_autodiff::dual::DualScalar;
    #[cfg(feature = "simd")]
    use sophus_autodiff::linalg::BatchScalarF64;

    use crate::lie_group::{
        factor_lie_group::RealFactorLieGroupTest,
        real_lie_group::RealLieGroupTest,
    };

    Rotation2F64::test_suite();
    #[cfg(feature = "simd")]
    Rotation2::<BatchScalarF64<8>, 8, 0, 0>::test_suite();

    Rotation2::<DualScalar<f64, 0, 0>, 1, 0, 0>::test_suite();
    #[cfg(feature = "simd")]
    Rotation2::<DualBatchScalar<8, 1, 1>, 8, 1, 1>::test_suite();

    Rotation2F64::run_real_tests();
    #[cfg(feature = "simd")]
    Rotation2::<BatchScalarF64<8>, 8, 0, 0>::run_real_tests();

    Rotation2F64::run_real_factor_tests();
    #[cfg(feature = "simd")]
    Rotation2::<BatchScalarF64<8>, 8, 0, 0>::run_real_factor_tests();
}

#[test]
fn small_angles_in_single_precision() {
    use approx::assert_abs_diff_eq;
    #[cfg(feature = "simd")]
    use sophus_autodiff::linalg::{
        BatchScalarF32,
        BatchVecF32,
    };

    use crate::{
        Isometry2,
        Isometry2F64,
    };

    type Rotation2F32 = Rotation2<f32, 1, 0, 0>;
    type Isometry2F32 = Isometry2<f32, 1, 0, 0>;

    for theta in [
        1e-7, 1e-6, 1e-5, 1e-4, 2e-4, 3e-4, 1e-3, 1.1e-3, 1.5e-3, 3e-3, 1e-2, 0.1, 1.0,
    ] {
        let t = VecF64::<1>::new(theta);
        let t_f32 = t.cast::<f32>();
        assert_abs_diff_eq!(
            Rotation2F32::mat_v(t_f32).cast::<f64>(),
            Rotation2F64::mat_v(t),
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            Rotation2F32::mat_v_inverse(t_f32).cast::<f64>(),
            Rotation2F64::mat_v_inverse(t),
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            Rotation2F32::dx_mat_v(t_f32)[0].cast::<f64>(),
            Rotation2F64::dx_mat_v(t)[0],
            epsilon = 1e-3
        );
        assert_abs_diff_eq!(
            Rotation2F32::dx_mat_v_inverse(t_f32)[0].cast::<f64>(),
            Rotation2F64::dx_mat_v_inverse(t)[0],
            epsilon = 1e-3
        );

        let tangent = [theta, 1.0, -0.5];
        let left_jacobian = Isometry2F64::left_jacobian(VecF64::from_array(tangent));
        assert_abs_diff_eq!(
            Isometry2F32::left_jacobian(VecF64::from_array(tangent).cast::<f32>()).cast::<f64>(),
            left_jacobian,
            epsilon = 1e-3
        );
        #[cfg(feature = "simd")]
        assert_abs_diff_eq!(
            Isometry2::<BatchScalarF32<4>, 4, 0, 0>::left_jacobian(BatchVecF32::from_f64_array(
                tangent
            ))
            .map(|entry| entry.extract_single(0) as f64),
            left_jacobian,
            epsilon = 1e-3
        );
    }
}

#[test]
fn test_nalgebra_interop() {
    use approx::assert_relative_eq;
    use sophus_autodiff::linalg::VecF64;

    use crate::Rotation2F64;

    let rotation = Rotation2F64::exp(VecF64::<1>::new(0.5));

    let na_unit_complex: nalgebra::UnitComplex<f64> = rotation.into();
    assert_relative_eq!(rotation.log()[0], na_unit_complex.angle(), epsilon = 1e-10);

    let roundtrip_rotation = Rotation2F64::from(na_unit_complex);
    assert_relative_eq!(
        rotation.params(),
        roundtrip_rotation.params(),
        epsilon = 1e-10
    );
}
