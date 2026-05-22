//! 带颜色容差的匹配内核：AVX512 / AVX2 / 标量三档。
//!
//! 容差比较的 SIMD 核心恒等式：
//! - `abs_diff(a,b) = subs_epu8(a,b) | subs_epu8(b,a)`（无符号饱和减双向取或）
//! - `abs_diff <= tol  ⟺  subs_epu8(abs_diff, tol) == 0`
//!
//! 三档结果逐位等价，由 `tests::tolerance_simd_matches_scalar` 对拍保证。

use std::arch::x86_64::*;

use crate::cpu::CPU_FEATURES;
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

/// 按运行时 CPU 能力分派容差匹配实现。
///
/// # Safety
/// 调用方必须保证 (i, j) 与子图像尺寸在主图像边界内。
pub(crate) unsafe fn perform_detailed_match_tolerance(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &ToleranceParams,
) -> bool {
    if CPU_FEATURES.has_avx512 {
        perform_detailed_match_tolerance_avx512(imgs, i, j, params)
    } else if CPU_FEATURES.has_avx2 {
        perform_detailed_match_tolerance_avx2(imgs, i, j, params)
    } else {
        perform_detailed_match_tolerance_standard(imgs, i, j, params)
    }
}

/// 首像素快速剔除：候选窗口左上角像素若是 ignore 色、或与子图首像素超容差，
/// 整窗即不可能匹配。三档共用，保证行为一致。
///
/// # Safety
/// 调用方必须保证 (i, j) 在主图像边界内。
#[inline(always)]
unsafe fn tolerance_first_pixel_reject(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &ToleranceParams,
) -> bool {
    let par_x = imgs.tup1.x;
    let start = (j * par_x * 4 + i * 4) as usize;
    let par_r = *imgs.numbers1.get_unchecked(start);
    let par_g = *imgs.numbers1.get_unchecked(start + 1);
    let par_b = *imgs.numbers1.get_unchecked(start + 2);

    if par_r == params.ignore_r && par_g == params.ignore_g && par_b == params.ignore_b {
        return true;
    }
    !color_match_with_tolerance(
        par_r, par_g, par_b,
        params.first_pixel_rgb.0, params.first_pixel_rgb.1, params.first_pixel_rgb.2,
        params.tolerance,
    )
}

// ========== 标量容差匹配 ==========

/// # Safety
/// 调用方必须保证 (i, j) 与子图像尺寸在主图像边界内。
pub(crate) unsafe fn perform_detailed_match_tolerance_standard(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &ToleranceParams,
) -> bool {
    if tolerance_first_pixel_reject(imgs, i, j, params) {
        return false;
    }

    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;
    let (ignore_r, ignore_g, ignore_b) = (params.ignore_r, params.ignore_g, params.ignore_b);
    let tolerance = params.tolerance;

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

    total_pixels > 0 && matched_pixels as f64 >= params.min_match_pixels
}

// ========== AVX2 容差匹配 ==========

/// # Safety
/// 调用方必须保证 (i, j) 与子图像尺寸在主图像边界内。
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn perform_detailed_match_tolerance_avx2(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &ToleranceParams,
) -> bool {
    if tolerance_first_pixel_reject(imgs, i, j, params) {
        return false;
    }

    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;
    let (ignore_r, ignore_g, ignore_b) = (params.ignore_r, params.ignore_g, params.ignore_b);
    let tolerance = params.tolerance;

    let tol_vec = _mm256_set1_epi8(tolerance as i8);
    // RGB 字节保留、A 字节清零的掩码（A 通道不参与容差判定）。
    let rgb_mask = _mm256_set1_epi32(0x00FFFFFF);
    // ignore 色按 RGBA 像素排布广播（A 取 0）。
    let ignore_pat = _mm256_set1_epi32(
        ignore_r as i32 | ((ignore_g as i32) << 8) | ((ignore_b as i32) << 16),
    );
    let zero = _mm256_setzero_si256();

    let mut matched_pixels = 0usize;
    let mut total_pixels = 0usize;

    for current_j in 0..sub_y {
        let sub_row = (current_j * sub_x * 4) as usize;
        let par_row = ((j + current_j) * par_x * 4 + i * 4) as usize;

        let full = (sub_x / 8) as usize;
        let rem = (sub_x % 8) as usize;

        for v in 0..full {
            let so = sub_row + v * 32;
            let po = par_row + v * 32;

            let sub_vec = _mm256_loadu_si256(numbers2.as_ptr().add(so) as *const __m256i);
            let par_vec = _mm256_loadu_si256(numbers1.as_ptr().add(po) as *const __m256i);

            // 逐字节 |par - sub|，再判 <= tol：超容差字节 > 0，容差内字节 = 0。A 字节清零。
            let abs = _mm256_or_si256(
                _mm256_subs_epu8(par_vec, sub_vec),
                _mm256_subs_epu8(sub_vec, par_vec),
            );
            let over = _mm256_and_si256(_mm256_subs_epu8(abs, tol_vec), rgb_mask);
            // 每像素 RGB 三字节皆 0 ⟺ 该 u32 == 0 ⟺ 像素在容差内。
            let pix_match = _mm256_cmpeq_epi32(over, zero);
            let match_bits = _mm256_movemask_ps(_mm256_castsi256_ps(pix_match)) as u32;

            // ignore：par 像素 RGB == ignore 色。
            let par_rgb = _mm256_and_si256(par_vec, rgb_mask);
            let ign = _mm256_cmpeq_epi32(par_rgb, ignore_pat);
            let ign_bits = _mm256_movemask_ps(_mm256_castsi256_ps(ign)) as u32;

            let valid = !ign_bits & 0xFF;
            total_pixels += valid.count_ones() as usize;
            matched_pixels += (match_bits & valid).count_ones() as usize;
        }

        for p in 0..rem {
            let idx = full * 8 + p;
            let so = sub_row + idx * 4;
            let po = par_row + idx * 4;

            let sub_r = *numbers2.get_unchecked(so);
            let sub_g = *numbers2.get_unchecked(so + 1);
            let sub_b = *numbers2.get_unchecked(so + 2);

            let par_r = *numbers1.get_unchecked(po);
            let par_g = *numbers1.get_unchecked(po + 1);
            let par_b = *numbers1.get_unchecked(po + 2);

            if par_r == ignore_r && par_g == ignore_g && par_b == ignore_b {
                continue;
            }
            total_pixels += 1;
            if color_match_with_tolerance(par_r, par_g, par_b, sub_r, sub_g, sub_b, tolerance) {
                matched_pixels += 1;
            }
        }
    }

    total_pixels > 0 && matched_pixels as f64 >= params.min_match_pixels
}

// ========== AVX512 容差匹配 ==========

/// # Safety
/// 调用方必须保证 (i, j) 与子图像尺寸在主图像边界内。
#[target_feature(enable = "avx512f", enable = "avx512bw")]
pub(crate) unsafe fn perform_detailed_match_tolerance_avx512(
    imgs: &ImagePair,
    i: u32,
    j: u32,
    params: &ToleranceParams,
) -> bool {
    if tolerance_first_pixel_reject(imgs, i, j, params) {
        return false;
    }

    let par_x = imgs.tup1.x;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;
    let numbers1 = imgs.numbers1;
    let numbers2 = imgs.numbers2;
    let (ignore_r, ignore_g, ignore_b) = (params.ignore_r, params.ignore_g, params.ignore_b);
    let tolerance = params.tolerance;

    let tol_vec = _mm512_set1_epi8(tolerance as i8);
    let rgb_mask = _mm512_set1_epi32(0x00FFFFFF);
    let ignore_pat = _mm512_set1_epi32(
        ignore_r as i32 | ((ignore_g as i32) << 8) | ((ignore_b as i32) << 16),
    );
    let zero = _mm512_setzero_si512();

    let mut matched_pixels = 0usize;
    let mut total_pixels = 0usize;

    for current_j in 0..sub_y {
        let sub_row = (current_j * sub_x * 4) as usize;
        let par_row = ((j + current_j) * par_x * 4 + i * 4) as usize;

        let full = (sub_x / 16) as usize;
        let rem = (sub_x % 16) as usize;

        for v in 0..full {
            let so = sub_row + v * 64;
            let po = par_row + v * 64;

            let sub_vec = _mm512_loadu_si512(numbers2.as_ptr().add(so) as *const __m512i);
            let par_vec = _mm512_loadu_si512(numbers1.as_ptr().add(po) as *const __m512i);

            let abs = _mm512_or_si512(
                _mm512_subs_epu8(par_vec, sub_vec),
                _mm512_subs_epu8(sub_vec, par_vec),
            );
            let over = _mm512_and_si512(_mm512_subs_epu8(abs, tol_vec), rgb_mask);
            // 每像素一位：u32 == 0 ⟺ 容差内。
            let match_mask = _mm512_cmpeq_epi32_mask(over, zero);

            let par_rgb = _mm512_and_si512(par_vec, rgb_mask);
            let ign_mask = _mm512_cmpeq_epi32_mask(par_rgb, ignore_pat);

            let valid = !ign_mask;
            total_pixels += valid.count_ones() as usize;
            matched_pixels += (match_mask & valid).count_ones() as usize;
        }

        for p in 0..rem {
            let idx = full * 16 + p;
            let so = sub_row + idx * 4;
            let po = par_row + idx * 4;

            let sub_r = *numbers2.get_unchecked(so);
            let sub_g = *numbers2.get_unchecked(so + 1);
            let sub_b = *numbers2.get_unchecked(so + 2);

            let par_r = *numbers1.get_unchecked(po);
            let par_g = *numbers1.get_unchecked(po + 1);
            let par_b = *numbers1.get_unchecked(po + 2);

            if par_r == ignore_r && par_g == ignore_g && par_b == ignore_b {
                continue;
            }
            total_pixels += 1;
            if color_match_with_tolerance(par_r, par_g, par_b, sub_r, sub_g, sub_b, tolerance) {
                matched_pixels += 1;
            }
        }
    }

    total_pixels > 0 && matched_pixels as f64 >= params.min_match_pixels
}
