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

    let ignore_color_r = _mm512_set1_epi8(params.ignore_r as i8);
    let ignore_color_g = _mm512_set1_epi8(params.ignore_g as i8);
    let ignore_color_b = _mm512_set1_epi8(params.ignore_b as i8);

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

                    if par_r == params.ignore_r && par_g == params.ignore_g && par_b == params.ignore_b {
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

    let ignore_color_r = _mm256_set1_epi8(params.ignore_r as i8);
    let ignore_color_g = _mm256_set1_epi8(params.ignore_g as i8);
    let ignore_color_b = _mm256_set1_epi8(params.ignore_b as i8);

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

                    let sub_r = _mm256_and_si256(sub_pixels, _mm256_set1_epi32(0x000000FF));
                    let sub_g = _mm256_and_si256(_mm256_srli_epi32(sub_pixels, 8), _mm256_set1_epi32(0x000000FF));
                    let sub_b = _mm256_and_si256(_mm256_srli_epi32(sub_pixels, 16), _mm256_set1_epi32(0x000000FF));

                    let par_r = _mm256_and_si256(par_pixels, _mm256_set1_epi32(0x000000FF));
                    let par_g = _mm256_and_si256(_mm256_srli_epi32(par_pixels, 8), _mm256_set1_epi32(0x000000FF));
                    let par_b = _mm256_and_si256(_mm256_srli_epi32(par_pixels, 16), _mm256_set1_epi32(0x000000FF));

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

                    if par_r == params.ignore_r && par_g == params.ignore_g && par_b == params.ignore_b {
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

            if par_r == params.ignore_r && par_g == params.ignore_g && par_b == params.ignore_b {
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
