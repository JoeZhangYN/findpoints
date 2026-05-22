//! SIMD 匹配内核：精确匹配（三档）、容差匹配、颜色比较。
//!
//! 修改 SIMD 实现只动本模块。`dispatch_detailed_match` 按运行时 CPU 能力选择内核。

pub(crate) mod color;
pub(crate) mod exact;
pub(crate) mod tolerance;

use crate::cpu::CPU_FEATURES;
use crate::image::ImagePair;
use exact::{
    perform_detailed_match_avx2, perform_detailed_match_avx512, perform_detailed_match_standard,
};

/// 精确匹配的派生参数。由 `ImagePair::build_match_params` 构造。
pub(crate) struct MatchParams {
    pub(crate) ignore_r: u8,
    pub(crate) ignore_g: u8,
    pub(crate) ignore_b: u8,
    pub(crate) first_pixel_r: u8,
    pub(crate) first_pixel_g: u8,
    pub(crate) first_pixel_b: u8,
    pub(crate) total_pixels: usize,
    pub(crate) min_match_pixels: usize,
}

#[inline(always)]
pub(crate) fn first_pixel_fast_check(par_r: u8, par_g: u8, par_b: u8, params: &MatchParams) -> bool {
    if par_r == params.ignore_r && par_g == params.ignore_g && par_b == params.ignore_b {
        return false;
    }
    par_r == params.first_pixel_r && par_g == params.first_pixel_g && par_b == params.first_pixel_b
}

#[inline(always)]
pub(crate) fn finalize_match(
    matched_pixels: usize,
    total_checked_pixels: usize,
    params: &MatchParams,
) -> bool {
    if total_checked_pixels == 0 {
        return false;
    }
    let final_match_rate = matched_pixels as f64 / total_checked_pixels as f64;
    final_match_rate >= (params.min_match_pixels as f64 / params.total_pixels as f64)
}

/// 按运行时 CPU 能力分派最合适的详细匹配实现。
///
/// # Safety
/// 见 `perform_detailed_match_standard`。
pub(crate) unsafe fn dispatch_detailed_match(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &MatchParams,
) -> bool {
    if CPU_FEATURES.has_avx512 {
        perform_detailed_match_avx512(imgs, i, j, params)
    } else if CPU_FEATURES.has_avx2 {
        perform_detailed_match_avx2(imgs, i, j, params)
    } else {
        perform_detailed_match_standard(imgs, i, j, params)
    }
}
