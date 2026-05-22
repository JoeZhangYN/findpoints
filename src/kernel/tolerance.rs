//! 带颜色容差的匹配内核（当前为标量实现）。

use crate::image::ImagePair;

#[inline(always)]
pub(crate) fn color_match_with_tolerance(
    c1_r: u8, c1_g: u8, c1_b: u8,
    c2_r: u8, c2_g: u8, c2_b: u8,
    tolerance: i32,
) -> bool {
    (c1_r as i32 - c2_r as i32).abs() <= tolerance
        && (c1_g as i32 - c2_g as i32).abs() <= tolerance
        && (c1_b as i32 - c2_b as i32).abs() <= tolerance
}

pub(crate) struct ToleranceParams {
    pub(crate) ignore_r: u8,
    pub(crate) ignore_g: u8,
    pub(crate) ignore_b: u8,
    pub(crate) tolerance: i32,
    pub(crate) first_pixel_rgb: (u8, u8, u8),
    pub(crate) min_match_pixels: f64,
}

/// # Safety
/// 调用方必须保证 (i, j) 与子图像尺寸在主图像边界内。
pub(crate) unsafe fn perform_detailed_match_tolerance(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &ToleranceParams,
) -> bool {
    let ignore_r = params.ignore_r;
    let ignore_g = params.ignore_g;
    let ignore_b = params.ignore_b;
    let tolerance = params.tolerance;
    let first_pixel_rgb = params.first_pixel_rgb;
    let min_match_pixels = params.min_match_pixels;
    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;

    let start_par_index = (j * par_x * 4 + i * 4) as usize;
    let par_r = *numbers1.get_unchecked(start_par_index);
    let par_g = *numbers1.get_unchecked(start_par_index + 1);
    let par_b = *numbers1.get_unchecked(start_par_index + 2);

    if par_r == ignore_r && par_g == ignore_g && par_b == ignore_b {
        return false;
    }
    if !color_match_with_tolerance(
        par_r, par_g, par_b,
        first_pixel_rgb.0, first_pixel_rgb.1, first_pixel_rgb.2,
        tolerance,
    ) {
        return false;
    }

    let mut matched_pixels = 0usize;
    let mut total_pixels = 0usize;

    for current_j in 0..sub_y {
        let sub_row_base = current_j * sub_x * 4;
        let par_row_base = (j + current_j) * par_x * 4 + i * 4;

        for current_i in 0..sub_x {
            let sub_index = (sub_row_base + current_i * 4) as usize;
            let par_index = (par_row_base + current_i * 4) as usize;

            let sub_r = *numbers2.get_unchecked(sub_index);
            let sub_g = *numbers2.get_unchecked(sub_index + 1);
            let sub_b = *numbers2.get_unchecked(sub_index + 2);

            let par_r = *numbers1.get_unchecked(par_index);
            let par_g = *numbers1.get_unchecked(par_index + 1);
            let par_b = *numbers1.get_unchecked(par_index + 2);

            if par_r == ignore_r && par_g == ignore_g && par_b == ignore_b {
                continue;
            }
            total_pixels += 1;
            if color_match_with_tolerance(par_r, par_g, par_b, sub_r, sub_g, sub_b, tolerance) {
                matched_pixels += 1;
            }
        }
    }

    total_pixels > 0 && matched_pixels as f64 >= min_match_pixels
}
