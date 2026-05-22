//! 并行查找编排：单点 / 多点核心逻辑。

use rayon::prelude::*;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

use crate::image::{resolve_scan_range, ImagePair};
use crate::kernel::dispatch_detailed_match;
use crate::kernel::tolerance::{perform_detailed_match_tolerance, ToleranceParams};
use crate::types::{FindAllConfig, MultipleResults, Region, Tuple};

pub(crate) struct FindBytesOptions {
    pub(crate) match_rate: f64,
    pub(crate) ignore_r: u8,
    pub(crate) ignore_g: u8,
    pub(crate) ignore_b: u8,
    pub(crate) tolerance: Option<u8>,
    pub(crate) region: Option<Region>,
}

/// 单点查找核心实现。
///
/// # Safety
/// 见 `crate::kernel::dispatch_detailed_match`。
pub(crate) unsafe fn find_bytes_core(imgs: &ImagePair, opts: &FindBytesOptions) -> Tuple {
    let par_x = imgs.tup1.x;
    let par_y = imgs.tup1.y;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;

    let (start_x, end_x, start_y, end_y) =
        match resolve_scan_range(par_x, par_y, sub_x, sub_y, opts.region) {
            Ok(range) => range,
            Err(_) => return Tuple::NOT_FOUND,
        };

    if let Some(tolerance) = opts.tolerance {
        let tol_params = ToleranceParams {
            ignore_r: opts.ignore_r,
            ignore_g: opts.ignore_g,
            ignore_b: opts.ignore_b,
            tolerance: tolerance as i32,
            first_pixel_rgb: (imgs.numbers2[0], imgs.numbers2[1], imgs.numbers2[2]),
            min_match_pixels: (sub_x as usize * sub_y as usize) as f64 * opts.match_rate,
        };

        let result = (start_x..=end_x).into_par_iter().find_map_any(|i| {
            for j in start_y..=end_y {
                if perform_detailed_match_tolerance(imgs, i, j, &tol_params) {
                    return Some(Tuple { x: i, y: j });
                }
            }
            None
        });
        return result.unwrap_or(Tuple::NOT_FOUND);
    }

    let match_params = imgs.build_match_params(
        opts.match_rate, opts.ignore_r, opts.ignore_g, opts.ignore_b,
    );

    let result = (start_x..=end_x).into_par_iter().find_map_any(|i| {
        for j in start_y..=end_y {
            if dispatch_detailed_match(imgs, i, j, &match_params) {
                return Some(Tuple { x: i, y: j });
            }
        }
        None
    });
    result.unwrap_or(Tuple::NOT_FOUND)
}

/// 多点查找核心实现。
///
/// # Safety
/// 见 `crate::kernel::dispatch_detailed_match`。返回的 `MultipleResults.points`
/// 必须通过 `FreeMultipleResults` 释放。
pub(crate) unsafe fn find_all_bytes_core(
    imgs: &ImagePair,
    region: Region,
    opts: &FindBytesOptions,
    config: FindAllConfig,
) -> MultipleResults {
    let par_x = imgs.tup1.x;
    let par_y = imgs.tup1.y;
    let sub_x = imgs.tup2.x;
    let sub_y = imgs.tup2.y;

    if region.x >= par_x || region.y >= par_y {
        return empty_multiple_results();
    }
    let region_end_x = (region.x + region.width).min(par_x);
    let region_end_y = (region.y + region.height).min(par_y);
    if region_end_x < region.x + sub_x || region_end_y < region.y + sub_y {
        return empty_multiple_results();
    }

    let match_params = imgs.build_match_params(
        opts.match_rate, opts.ignore_r, opts.ignore_g, opts.ignore_b,
    );

    let capacity = config.max_results.max(0) as usize;
    let results: Mutex<Vec<Tuple>> = Mutex::new(Vec::with_capacity(capacity));
    let found_count = AtomicI32::new(0);

    let strip_height = (sub_y as usize).max(50);
    let num_strips = ((region_end_y - region.y) as usize).div_ceil(strip_height);

    (0..num_strips).into_par_iter().for_each(|strip_idx| {
        let strip_start_y = region.y + (strip_idx * strip_height) as u32;
        let strip_end_y = (strip_start_y + strip_height as u32 + sub_y).min(region_end_y);

        if config.early_exit && found_count.load(Ordering::Relaxed) >= config.max_results {
            return;
        }

        for j in strip_start_y..=strip_end_y.saturating_sub(sub_y) {
            for i in region.x..=region_end_x - sub_x {
                if config.early_exit && found_count.load(Ordering::Relaxed) >= config.max_results {
                    return;
                }

                if !dispatch_detailed_match(imgs, i, j, &match_params) {
                    continue;
                }

                if config.min_distance > 0 {
                    let mut guard = results.lock().unwrap_or_else(|e| e.into_inner());
                    let too_close = guard.iter().any(|existing| {
                        let dx = (existing.x as i32 - i as i32).abs();
                        let dy = (existing.y as i32 - j as i32).abs();
                        dx < config.min_distance && dy < config.min_distance
                    });
                    if !too_close {
                        guard.push(Tuple { x: i, y: j });
                        found_count.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    results
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(Tuple { x: i, y: j });
                    found_count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    });

    let mut final_results = results.into_inner().unwrap_or_else(|e| e.into_inner());
    let count = final_results.len() as i32;
    let capacity = final_results.capacity() as i32;
    let points = final_results.as_mut_ptr();
    std::mem::forget(final_results);

    MultipleResults { points, count, capacity }
}

pub(crate) fn empty_multiple_results() -> MultipleResults {
    MultipleResults {
        points: std::ptr::null_mut(),
        count: 0,
        capacity: 0,
    }
}
