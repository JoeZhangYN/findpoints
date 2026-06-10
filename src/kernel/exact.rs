//! 精确匹配的三档 SIMD 内核：AVX512 / AVX2 / 标量。

use std::arch::x86_64::*;

use super::{finalize_match, first_pixel_fast_check, MatchParams};
use crate::image::ImagePair;

// ========== AVX512 详细匹配 ==========

#[target_feature(enable = "avx512f", enable = "avx512bw")]
pub(crate) unsafe fn perform_detailed_match_avx512(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &MatchParams,
) -> bool {
    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;

    let start_par_index = (j * par_x * 4 + i * 4) as usize;
    let par_r = *numbers1.get_unchecked(start_par_index);
    let par_g = *numbers1.get_unchecked(start_par_index + 1);
    let par_b = *numbers1.get_unchecked(start_par_index + 2);
    if !first_pixel_fast_check(par_r, par_g, par_b, params) {
        return false;
    }

    let ignore_color_r = _mm512_set1_epi8(params.ignore.r as i8);
    let ignore_color_g = _mm512_set1_epi8(params.ignore.g as i8);
    let ignore_color_b = _mm512_set1_epi8(params.ignore.b as i8);

    // 循环不变量：RGBA 交错 → 单通道聚拢的 shuffle 控制向量。
    // 提到候选循环外构造一次（旧代码在四层循环最内层重建）。
    let shuffle_r = _mm512_set_epi8(
        60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0,
        60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0,
        60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0,
        60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0,
    );
    let shuffle_g = _mm512_set_epi8(
        61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1,
        61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1,
        61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1,
        61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1,
    );
    let shuffle_b = _mm512_set_epi8(
        62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2,
        62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2,
        62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2,
        62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2,
    );

    let mut matched_pixels = 0usize;
    let mut total_checked_pixels = 0usize;

    for block_j in (0..sub_y).step_by(4) {
        let actual_block_height = std::cmp::min(4, sub_y - block_j);

        for block_i in (0..sub_x).step_by(16) {
            let actual_block_width = std::cmp::min(16, sub_x - block_i);

            for local_j in 0..actual_block_height {
                let row_j = block_j + local_j;
                let sub_row_start = (row_j * sub_x * 4) as usize;
                let par_row_start = ((j + row_j) * par_x * 4 + (i + block_i) * 4) as usize;

                let pixels_remaining = actual_block_width;
                let full_vectors = pixels_remaining / 16;
                let remaining_pixels = pixels_remaining % 16;

                for vec_idx in 0..full_vectors {
                    let sub_offset = sub_row_start + ((block_i + vec_idx * 16) * 4) as usize;
                    let par_offset = par_row_start + (vec_idx * 16 * 4) as usize;

                    if par_offset + 64 > numbers1.len() || sub_offset + 64 > numbers2.len() {
                        break;
                    }

                    let sub_pixels = _mm512_loadu_si512(numbers2.as_ptr().add(sub_offset) as *const __m512i);
                    let par_pixels = _mm512_loadu_si512(numbers1.as_ptr().add(par_offset) as *const __m512i);

                    let sub_r = _mm512_shuffle_epi8(sub_pixels, shuffle_r);
                    let sub_g = _mm512_shuffle_epi8(sub_pixels, shuffle_g);
                    let sub_b = _mm512_shuffle_epi8(sub_pixels, shuffle_b);

                    let par_r = _mm512_shuffle_epi8(par_pixels, shuffle_r);
                    let par_g = _mm512_shuffle_epi8(par_pixels, shuffle_g);
                    let par_b = _mm512_shuffle_epi8(par_pixels, shuffle_b);

                    let ignore_mask_r = _mm512_cmpeq_epi8_mask(par_r, ignore_color_r);
                    let ignore_mask_g = _mm512_cmpeq_epi8_mask(par_g, ignore_color_g);
                    let ignore_mask_b = _mm512_cmpeq_epi8_mask(par_b, ignore_color_b);
                    let ignore_mask = ignore_mask_r & ignore_mask_g & ignore_mask_b;

                    let match_r = _mm512_cmpeq_epi8_mask(sub_r, par_r);
                    let match_g = _mm512_cmpeq_epi8_mask(sub_g, par_g);
                    let match_b = _mm512_cmpeq_epi8_mask(sub_b, par_b);
                    let match_mask = match_r & match_g & match_b;

                    let valid_match_mask = match_mask & !ignore_mask;
                    let valid_pixel_mask = !ignore_mask;

                    matched_pixels += valid_match_mask.count_ones() as usize / 4;
                    total_checked_pixels += valid_pixel_mask.count_ones() as usize / 4;
                }

                for pixel_idx in 0..remaining_pixels {
                    let pixel_offset = block_i + full_vectors * 16 + pixel_idx;
                    let sub_offset = sub_row_start + (pixel_offset * 4) as usize;
                    let par_offset = par_row_start + ((full_vectors * 16 + pixel_idx) * 4) as usize;

                    let sub_r = *numbers2.get_unchecked(sub_offset);
                    let sub_g = *numbers2.get_unchecked(sub_offset + 1);
                    let sub_b = *numbers2.get_unchecked(sub_offset + 2);

                    let par_r = *numbers1.get_unchecked(par_offset);
                    let par_g = *numbers1.get_unchecked(par_offset + 1);
                    let par_b = *numbers1.get_unchecked(par_offset + 2);

                    if params.ignore.matches(par_r, par_g, par_b) {
                        continue;
                    }
                    total_checked_pixels += 1;
                    if sub_r == par_r && sub_g == par_g && sub_b == par_b {
                        matched_pixels += 1;
                    }
                }
            }

            let remaining_pixels = params.total_pixels - total_checked_pixels;
            let max_possible_matches = matched_pixels + remaining_pixels;
            if max_possible_matches < params.min_match_pixels {
                return false;
            }
        }
    }

    finalize_match(matched_pixels, total_checked_pixels, params)
}

// ========== F4：行内 SIMD first-pixel 预筛扫描 ==========
//
// 当前 `find_bytes_core` 对每个候选 (i,j) 调一次 `#[target_feature]` 的 detailed
// 内核——跨 target_feature 边界不内联，每候选都付一次非内联调用 + 标量首像素读。
// 噪声/高熵场景下绝大多数候选首像素即失败，这层调用开销是单线程扫描的主成本。
//
// 预筛把整行候选按 16(AVX512)/8(AVX2) 批量比对锚点色：一条 SIMD 出候选位 mask，
// 只对置位 bit 调 detailed 内核（同 target_feature → 可内联）。返回该行第一个匹配 x。
// i0..=i1 为合法候选 x 区间（含端点），由调用方保证 i1 <= par_x - sub_x。

// --- SIMD first-pixel 命中位 mask helper（与 `first_pixel_fast_check` 逐位等价）---
// 抽出唯一的 SIMD mask 逻辑，供 first/collect 两种行扫描复用（应抽尽抽：避免 6 处拷贝）。
// 锚点/ignore 已按 RGBA(A=0) 广播；返回每候选 1 bit（1=首像素命中且非 ignore）。

/// # Safety
/// `ptr` 起始的 8 像素(32B)须在 `numbers1` 边界内。
#[target_feature(enable = "avx2")]
unsafe fn first_pixel_mask_avx2(
    ptr: *const u8, anchor_pat: __m256i, ignore_pat: __m256i, rgb_mask: __m256i,
) -> u32 {
    let v = _mm256_loadu_si256(ptr as *const __m256i);
    let par_rgb = _mm256_and_si256(v, rgb_mask);
    let anchor_eq = _mm256_cmpeq_epi32(par_rgb, anchor_pat);
    let ignore_eq = _mm256_cmpeq_epi32(par_rgb, ignore_pat);
    let anchor_bits = _mm256_movemask_ps(_mm256_castsi256_ps(anchor_eq)) as u32;
    let ignore_bits = _mm256_movemask_ps(_mm256_castsi256_ps(ignore_eq)) as u32;
    anchor_bits & !ignore_bits & 0xFF
}

/// # Safety
/// `ptr` 起始的 16 像素(64B)须在 `numbers1` 边界内。
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn first_pixel_mask_avx512(
    ptr: *const u8, anchor_pat: __m512i, ignore_pat: __m512i, rgb_mask: __m512i,
) -> u16 {
    let v = _mm512_loadu_si512(ptr as *const __m512i);
    let par_rgb = _mm512_and_si512(v, rgb_mask);
    let anchor_eq = _mm512_cmpeq_epi32_mask(par_rgb, anchor_pat);
    let ignore_eq = _mm512_cmpeq_epi32_mask(par_rgb, ignore_pat);
    anchor_eq & !ignore_eq
}

#[inline(always)]
fn anchor_pat_i32(params: &MatchParams) -> i32 {
    params.first_pixel_r as i32
        | ((params.first_pixel_g as i32) << 8)
        | ((params.first_pixel_b as i32) << 16)
}

// --- 单点：返回行内第一个匹配 x ---

/// 标量回退：无 AVX2/AVX512 时逐候选。
///
/// # Safety
/// 见 `perform_detailed_match_standard`。
pub(crate) unsafe fn scan_row_first_scalar(
    imgs: &ImagePair, j: u32, i0: u32, i1: u32, params: &MatchParams,
) -> Option<u32> {
    (i0..=i1).find(|&i| perform_detailed_match_standard(imgs, i, j, params))
}

/// # Safety
/// 见 `perform_detailed_match_avx2`。
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn scan_row_first_avx2(
    imgs: &ImagePair, j: u32, i0: u32, i1: u32, params: &MatchParams,
) -> Option<u32> {
    let base = imgs.numbers1.as_ptr().add((j * imgs.tup1.x * 4) as usize);
    let rgb_mask = _mm256_set1_epi32(0x00FFFFFF);
    let anchor_pat = _mm256_set1_epi32(anchor_pat_i32(params));
    let ignore_pat = _mm256_set1_epi32(params.ignore.packed_rgb_i32());

    let mut i = i0;
    while i + 8 <= i1 + 1 {
        let mut mask = first_pixel_mask_avx2(base.add((i as usize) * 4), anchor_pat, ignore_pat, rgb_mask);
        while mask != 0 {
            let ci = i + mask.trailing_zeros();
            if perform_detailed_match_avx2(imgs, ci, j, params) {
                return Some(ci);
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    while i <= i1 {
        if perform_detailed_match_avx2(imgs, i, j, params) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// # Safety
/// 见 `perform_detailed_match_avx512`。
#[target_feature(enable = "avx512f", enable = "avx512bw")]
pub(crate) unsafe fn scan_row_first_avx512(
    imgs: &ImagePair, j: u32, i0: u32, i1: u32, params: &MatchParams,
) -> Option<u32> {
    let base = imgs.numbers1.as_ptr().add((j * imgs.tup1.x * 4) as usize);
    let rgb_mask = _mm512_set1_epi32(0x00FFFFFF);
    let anchor_pat = _mm512_set1_epi32(anchor_pat_i32(params));
    let ignore_pat = _mm512_set1_epi32(params.ignore.packed_rgb_i32());

    let mut i = i0;
    while i + 16 <= i1 + 1 {
        let mut mask = first_pixel_mask_avx512(base.add((i as usize) * 4), anchor_pat, ignore_pat, rgb_mask);
        while mask != 0 {
            let ci = i + mask.trailing_zeros();
            if perform_detailed_match_avx512(imgs, ci, j, params) {
                return Some(ci);
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    while i <= i1 {
        if perform_detailed_match_avx512(imgs, i, j, params) {
            return Some(i);
        }
        i += 1;
    }
    None
}

// --- 多点：收集行内全部匹配 x（升序），供 find_all 使用 ---

/// # Safety
/// 见 `perform_detailed_match_standard`。
pub(crate) unsafe fn scan_row_collect_scalar(
    imgs: &ImagePair, j: u32, i0: u32, i1: u32, params: &MatchParams,
) -> Vec<u32> {
    (i0..=i1)
        .filter(|&i| perform_detailed_match_standard(imgs, i, j, params))
        .collect()
}

/// # Safety
/// 见 `perform_detailed_match_avx2`。
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn scan_row_collect_avx2(
    imgs: &ImagePair, j: u32, i0: u32, i1: u32, params: &MatchParams,
) -> Vec<u32> {
    let base = imgs.numbers1.as_ptr().add((j * imgs.tup1.x * 4) as usize);
    let rgb_mask = _mm256_set1_epi32(0x00FFFFFF);
    let anchor_pat = _mm256_set1_epi32(anchor_pat_i32(params));
    let ignore_pat = _mm256_set1_epi32(params.ignore.packed_rgb_i32());

    let mut out = Vec::new();
    let mut i = i0;
    while i + 8 <= i1 + 1 {
        let mut mask = first_pixel_mask_avx2(base.add((i as usize) * 4), anchor_pat, ignore_pat, rgb_mask);
        while mask != 0 {
            let ci = i + mask.trailing_zeros();
            if perform_detailed_match_avx2(imgs, ci, j, params) {
                out.push(ci);
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    while i <= i1 {
        if perform_detailed_match_avx2(imgs, i, j, params) {
            out.push(i);
        }
        i += 1;
    }
    out
}

/// # Safety
/// 见 `perform_detailed_match_avx512`。
#[target_feature(enable = "avx512f", enable = "avx512bw")]
pub(crate) unsafe fn scan_row_collect_avx512(
    imgs: &ImagePair, j: u32, i0: u32, i1: u32, params: &MatchParams,
) -> Vec<u32> {
    let base = imgs.numbers1.as_ptr().add((j * imgs.tup1.x * 4) as usize);
    let rgb_mask = _mm512_set1_epi32(0x00FFFFFF);
    let anchor_pat = _mm512_set1_epi32(anchor_pat_i32(params));
    let ignore_pat = _mm512_set1_epi32(params.ignore.packed_rgb_i32());

    let mut out = Vec::new();
    let mut i = i0;
    while i + 16 <= i1 + 1 {
        let mut mask = first_pixel_mask_avx512(base.add((i as usize) * 4), anchor_pat, ignore_pat, rgb_mask);
        while mask != 0 {
            let ci = i + mask.trailing_zeros();
            if perform_detailed_match_avx512(imgs, ci, j, params) {
                out.push(ci);
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    while i <= i1 {
        if perform_detailed_match_avx512(imgs, i, j, params) {
            out.push(i);
        }
        i += 1;
    }
    out
}

// ========== AVX2 详细匹配 ==========

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn perform_detailed_match_avx2(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &MatchParams,
) -> bool {
    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;

    let start_par_index = (j * par_x * 4 + i * 4) as usize;
    let par_r = *numbers1.get_unchecked(start_par_index);
    let par_g = *numbers1.get_unchecked(start_par_index + 1);
    let par_b = *numbers1.get_unchecked(start_par_index + 2);
    if !first_pixel_fast_check(par_r, par_g, par_b, params) {
        return false;
    }

    let ignore_color_r = _mm256_set1_epi8(params.ignore.r as i8);
    let ignore_color_g = _mm256_set1_epi8(params.ignore.g as i8);
    let ignore_color_b = _mm256_set1_epi8(params.ignore.b as i8);
    // 循环不变量：单通道字节掩码，提到候选循环外构造一次。
    let mask_ff = _mm256_set1_epi32(0x000000FF);

    let mut matched_pixels = 0usize;
    let mut total_checked_pixels = 0usize;

    for block_j in (0..sub_y).step_by(4) {
        let actual_block_height = std::cmp::min(4, sub_y - block_j);

        for block_i in (0..sub_x).step_by(8) {
            let actual_block_width = std::cmp::min(8, sub_x - block_i);

            for local_j in 0..actual_block_height {
                let row_j = block_j + local_j;
                let sub_row_start = (row_j * sub_x * 4) as usize;
                let par_row_start = ((j + row_j) * par_x * 4 + (i + block_i) * 4) as usize;

                let pixels_remaining = actual_block_width;
                let full_vectors = pixels_remaining / 8;
                let remaining_pixels = pixels_remaining % 8;

                for vec_idx in 0..full_vectors {
                    let sub_offset = sub_row_start + ((block_i + vec_idx * 8) * 4) as usize;
                    let par_offset = par_row_start + (vec_idx * 8 * 4) as usize;

                    if par_offset + 32 > numbers1.len() || sub_offset + 32 > numbers2.len() {
                        break;
                    }

                    let sub_pixels =
                        _mm256_loadu_si256(numbers2.as_ptr().add(sub_offset) as *const __m256i);
                    let par_pixels =
                        _mm256_loadu_si256(numbers1.as_ptr().add(par_offset) as *const __m256i);

                    let sub_r = _mm256_and_si256(sub_pixels, mask_ff);
                    let sub_g = _mm256_and_si256(_mm256_srli_epi32(sub_pixels, 8), mask_ff);
                    let sub_b = _mm256_and_si256(_mm256_srli_epi32(sub_pixels, 16), mask_ff);

                    let par_r = _mm256_and_si256(par_pixels, mask_ff);
                    let par_g = _mm256_and_si256(_mm256_srli_epi32(par_pixels, 8), mask_ff);
                    let par_b = _mm256_and_si256(_mm256_srli_epi32(par_pixels, 16), mask_ff);

                    let ignore_mask_r = _mm256_cmpeq_epi8(par_r, ignore_color_r);
                    let ignore_mask_g = _mm256_cmpeq_epi8(par_g, ignore_color_g);
                    let ignore_mask_b = _mm256_cmpeq_epi8(par_b, ignore_color_b);
                    let ignore_mask = _mm256_and_si256(
                        _mm256_and_si256(ignore_mask_r, ignore_mask_g),
                        ignore_mask_b,
                    );

                    let match_r = _mm256_cmpeq_epi8(sub_r, par_r);
                    let match_g = _mm256_cmpeq_epi8(sub_g, par_g);
                    let match_b = _mm256_cmpeq_epi8(sub_b, par_b);
                    let match_mask = _mm256_and_si256(_mm256_and_si256(match_r, match_g), match_b);

                    let valid_match_mask = _mm256_andnot_si256(ignore_mask, match_mask);
                    let valid_pixel_mask = _mm256_xor_si256(ignore_mask, _mm256_set1_epi8(-1));

                    let matched_bytes = _mm256_movemask_epi8(valid_match_mask).count_ones() as usize;
                    let total_bytes = _mm256_movemask_epi8(valid_pixel_mask).count_ones() as usize;

                    matched_pixels += matched_bytes / 4;
                    total_checked_pixels += total_bytes / 4;
                }

                for pixel_idx in 0..remaining_pixels {
                    let pixel_offset = block_i + full_vectors * 8 + pixel_idx;
                    let sub_offset = sub_row_start + (pixel_offset * 4) as usize;
                    let par_offset = par_row_start + ((full_vectors * 8 + pixel_idx) * 4) as usize;

                    let sub_r = *numbers2.get_unchecked(sub_offset);
                    let sub_g = *numbers2.get_unchecked(sub_offset + 1);
                    let sub_b = *numbers2.get_unchecked(sub_offset + 2);

                    let par_r = *numbers1.get_unchecked(par_offset);
                    let par_g = *numbers1.get_unchecked(par_offset + 1);
                    let par_b = *numbers1.get_unchecked(par_offset + 2);

                    if params.ignore.matches(par_r, par_g, par_b) {
                        continue;
                    }
                    total_checked_pixels += 1;
                    if sub_r == par_r && sub_g == par_g && sub_b == par_b {
                        matched_pixels += 1;
                    }
                }
            }

            let remaining_pixels = params.total_pixels - total_checked_pixels;
            let max_possible_matches = matched_pixels + remaining_pixels;
            if max_possible_matches < params.min_match_pixels {
                return false;
            }
        }
    }

    finalize_match(matched_pixels, total_checked_pixels, params)
}

// ========== 标量详细匹配 ==========

/// # Safety
/// 调用方必须保证 (i, j) 与子图像尺寸在主图像边界内。
pub(crate) unsafe fn perform_detailed_match_standard(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &MatchParams,
) -> bool {
    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;

    let start_par_index = (j * par_x * 4 + i * 4) as usize;
    let par_r = *numbers1.get_unchecked(start_par_index);
    let par_g = *numbers1.get_unchecked(start_par_index + 1);
    let par_b = *numbers1.get_unchecked(start_par_index + 2);
    if !first_pixel_fast_check(par_r, par_g, par_b, params) {
        return false;
    }

    let mut matched_pixels = 0usize;
    let mut total_checked_pixels = 0usize;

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

            if params.ignore.matches(par_r, par_g, par_b) {
                continue;
            }
            total_checked_pixels += 1;
            if sub_r == par_r && sub_g == par_g && sub_b == par_b {
                matched_pixels += 1;
            }
        }

        let remaining_pixels = params.total_pixels - total_checked_pixels;
        let max_possible_matches = matched_pixels + remaining_pixels;
        if max_possible_matches < params.min_match_pixels {
            return false;
        }
    }

    finalize_match(matched_pixels, total_checked_pixels, params)
}
