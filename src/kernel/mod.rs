//! SIMD 匹配内核：精确匹配（三档）、容差匹配、颜色比较。
//!
//! 修改 SIMD 实现只动本模块。`scan_row_first` / `scan_row_collect` 按运行时
//! CPU 能力选择内核（行内 SIMD first-pixel 预筛 + 命中位调 detailed）。

pub(crate) mod color;
pub(crate) mod exact;
pub(crate) mod tolerance;

use crate::cpu::CPU_FEATURES;
use crate::image::ImagePair;
use color::IgnoreColor;
use exact::{
    scan_row_collect_avx2, scan_row_collect_avx512, scan_row_collect_scalar, scan_row_first_avx2,
    scan_row_first_avx512, scan_row_first_scalar,
};

/// 精确匹配的派生参数。由 `ImagePair::build_match_params` 构造。
pub(crate) struct MatchParams {
    pub(crate) ignore: IgnoreColor,
    pub(crate) first_pixel_r: u8,
    pub(crate) first_pixel_g: u8,
    pub(crate) first_pixel_b: u8,
    pub(crate) total_pixels: usize,
    pub(crate) min_match_pixels: usize,
}

#[inline(always)]
pub(crate) fn first_pixel_fast_check(par_r: u8, par_g: u8, par_b: u8, params: &MatchParams) -> bool {
    if params.ignore.matches(par_r, par_g, par_b) {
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

/// F4：行内 SIMD first-pixel 预筛扫描，返回行 `j` 上 `[i0, i1]` 区间第一个匹配的 x。
/// 语义与「逐候选首像素检查 + detailed 匹配，取首个 true」一致，仅把首像素剔除批量化。
///
/// # Safety
/// 见 `exact::perform_detailed_match_standard`；调用方须保证 `i1 <= par_x - sub_x`。
pub(crate) unsafe fn scan_row_first(
    imgs: &ImagePair,
    j: u32,
    i0: u32,
    i1: u32,
    params: &MatchParams,
) -> Option<u32> {
    if CPU_FEATURES.has_avx512 {
        scan_row_first_avx512(imgs, j, i0, i1, params)
    } else if CPU_FEATURES.has_avx2 {
        scan_row_first_avx2(imgs, j, i0, i1, params)
    } else {
        scan_row_first_scalar(imgs, j, i0, i1, params)
    }
}

/// F4 多点变体：返回行 `j` 上 `[i0, i1]` 区间**全部**匹配 x（升序）。
/// 语义与「逐候选首像素检查 + detailed 匹配，收集所有 true」一致。
///
/// # Safety
/// 见 `exact::perform_detailed_match_standard`；调用方须保证 `i1 <= par_x - sub_x`。
pub(crate) unsafe fn scan_row_collect(
    imgs: &ImagePair,
    j: u32,
    i0: u32,
    i1: u32,
    params: &MatchParams,
) -> Vec<u32> {
    if CPU_FEATURES.has_avx512 {
        scan_row_collect_avx512(imgs, j, i0, i1, params)
    } else if CPU_FEATURES.has_avx2 {
        scan_row_collect_avx2(imgs, j, i0, i1, params)
    } else {
        scan_row_collect_scalar(imgs, j, i0, i1, params)
    }
}
