use sophus_autodiff::linalg::SVec;

use crate::prelude::*;

/// Bilinear interpolated single-channel f32 image lookup
pub fn interpolate_f32<'a, I: IsImageView<'a, 2, 0, f32, f32, 1, 1>>(
    img: &'a I,
    uv: SVec<f32, 2>,
) -> f32 {
    let image_size = img.image_size();

    let iu = uv[0].trunc() as usize;
    let iv = uv[1].trunc() as usize;
    let frac_u: f32 = uv[0].fract();
    let frac_v: f32 = uv[1].fract();
    let u = iu;
    let v = iv;

    let u_corner_case = u == image_size.width - 1;
    let v_corner_case = v == image_size.height - 1;

    let val00: f32 = img.pixel(u, v);
    let val01: f32 = if v_corner_case {
        val00
    } else {
        img.pixel(u, v + 1)
    };
    let val10: f32 = if u_corner_case {
        val00
    } else {
        img.pixel(u + 1, v)
    };
    let val11: f32 = if u_corner_case {
        val01
    } else if v_corner_case {
        val10
    } else {
        img.pixel(u + 1, v + 1)
    };

    val00 * (1.0 - frac_u) * (1.0 - frac_v)
        + val01 * ((1.0 - frac_u) * frac_v)
        + val10 * (frac_u * (1.0 - frac_v))
        + val11 * (frac_u * frac_v)
}

/// Bilinear interpolated multi-channel f32 image lookup
pub fn interpolate_xf32<
    'a,
    const ROWS: usize,
    I: IsImageView<'a, 3, 1, f32, SVec<f32, ROWS>, ROWS, 1>,
>(
    img: &'a I,
    uv: SVec<f32, 2>,
) -> SVec<f32, ROWS> {
    let image_size = img.image_size();

    let iu = uv[0].trunc() as usize;
    let iv = uv[1].trunc() as usize;
    let frac_u: f32 = uv[0].fract();
    let frac_v: f32 = uv[1].fract();
    let u = iu;
    let v = iv;

    let u_corner_case = u == image_size.width - 1;
    let v_corner_case = v == image_size.height - 1;

    let val00: SVec<f32, ROWS> = img.pixel(u, v);
    let val01: SVec<f32, ROWS> = if v_corner_case {
        val00
    } else {
        img.pixel(u, v + 1)
    };
    let val10: SVec<f32, ROWS> = if u_corner_case {
        val00
    } else {
        img.pixel(u + 1, v)
    };
    let val11: SVec<f32, ROWS> = if u_corner_case {
        val01
    } else if v_corner_case {
        val10
    } else {
        img.pixel(u + 1, v + 1)
    };

    val00 * (1.0 - frac_u) * (1.0 - frac_v)
        + val01 * ((1.0 - frac_u) * frac_v)
        + val10 * (frac_u * (1.0 - frac_v))
        + val11 * (frac_u * frac_v)
}

#[test]
fn interpolation_at_the_border() {
    use approx::assert_abs_diff_eq;

    use crate::{
        ImageSize,
        MutImage2F32,
        MutImageF32,
    };

    let image_size = ImageSize {
        width: 3,
        height: 2,
    };
    let mut img = MutImageF32::from_image_size(image_size);
    let mut img2 = MutImage2F32::from_image_size(image_size);
    for v in 0..2 {
        for u in 0..3 {
            let val = (1 + u * u + 10 * v) as f32;
            *img.mut_pixel(u, v) = val;
            *img2.mut_pixel(u, v) = SVec::<f32, 2>::new(val, -val);
        }
    }

    // Beyond the center of the last pixel, the image is constant in that direction.
    for (u, v, expected) in [
        (2.0, 0.5, 10.0),
        (2.4, 0.5, 10.0),
        (2.4, 1.0, 15.0),
        (2.4, 1.4, 15.0),
        (0.5, 1.0, 11.5),
        (0.5, 1.4, 11.5),
        (1.5, 1.4, 13.5),
    ] {
        let uv = SVec::<f32, 2>::new(u, v);
        assert_abs_diff_eq!(interpolate_f32(&img, uv), expected, epsilon = 1e-5);
        assert_abs_diff_eq!(
            interpolate_xf32(&img2, uv),
            SVec::<f32, 2>::new(expected, -expected),
            epsilon = 1e-5
        );
    }
}
