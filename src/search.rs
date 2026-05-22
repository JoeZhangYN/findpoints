//! 并行查找编排：单点 / 多点核心逻辑。

use rayon::prelude::*;
use std::sync::atomic::{AtomicI32, Ordering};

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

        // 按行并行：图像行优先存储，行内 i 递增使候选窗口水平滑动，cache 复用更好。
        let result = (start_y..=end_y).into_par_iter().find_map_any(|j| {
            for i in start_x..=end_x {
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

    // 按行并行（理由同容差路径）。
    let result = (start_y..=end_y).into_par_iter().find_map_any(|j| {
        for i in start_x..=end_x {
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
/// 三段式：并行按行扫描（每行独立 `Vec`，无锁）→ `collect` 保序收集（按 (y,x)
/// 升序）→ 单线程 `min_distance` 贪心去重 + `max_results` 硬截断。
///
/// 每个候选行 `j` 仅由一个 rayon 迭代处理，天然无重叠——消除了旧 strip 方案
/// 边界行被两个 strip 各扫一次导致的重复点。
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

    // 候选起点 (i, j) 的合法上界（含）。
    let last_i = region_end_x - sub_x;
    let last_j = region_end_y - sub_y;
    let max_results = config.max_results.max(0);
    let found_count = AtomicI32::new(0);

    // Pass 1：并行按行扫描。`collect` 保持顺序 → matches 按 (y, x) 升序。
    let matches: Vec<Tuple> = (region.y..=last_j)
        .into_par_iter()
        .flat_map_iter(|j| {
            let mut row: Vec<Tuple> = Vec::new();
            let exhausted =
                config.early_exit && found_count.load(Ordering::Relaxed) >= max_results;
            if !exhausted {
                for i in region.x..=last_i {
                    if dispatch_detailed_match(imgs, i, j, &match_params) {
                        row.push(Tuple { x: i, y: j });
                        found_count.fetch_add(1, Ordering::Relaxed);
                        if config.early_exit
                            && found_count.load(Ordering::Relaxed) >= max_results
                        {
                            break;
                        }
                    }
                }
            }
            row.into_iter()
        })
        .collect();

    // Pass 2：单线程后处理，结果确定。
    let kept = postprocess_matches(matches, config.min_distance, max_results);
    into_multiple_results(kept)
}

/// `min_distance` 贪心去重 + `max_results` 硬截断。
///
/// 输入须按 (y, x) 升序——贪心遍历顺序固定，故输出确定。
fn postprocess_matches(matches: Vec<Tuple>, min_distance: i32, max_results: i32) -> Vec<Tuple> {
    let cap = max_results.max(0) as usize;

    let mut kept: Vec<Tuple> = if min_distance > 0 {
        let mut acc: Vec<Tuple> = Vec::new();
        for p in matches {
            let too_close = acc.iter().any(|e| {
                let dx = (e.x as i32 - p.x as i32).abs();
                let dy = (e.y as i32 - p.y as i32).abs();
                dx < min_distance && dy < min_distance
            });
            if !too_close {
                acc.push(p);
            }
        }
        acc
    } else {
        matches
    };

    if kept.len() > cap {
        kept.truncate(cap);
    }
    kept
}

/// 把拥有所有权的 `Vec<Tuple>` 移交为 FFI 的 `MultipleResults`（裸指针 + forget）。
fn into_multiple_results(mut v: Vec<Tuple>) -> MultipleResults {
    let count = v.len() as i32;
    let capacity = v.capacity() as i32;
    let points = v.as_mut_ptr();
    std::mem::forget(v);
    MultipleResults { points, count, capacity }
}

pub(crate) fn empty_multiple_results() -> MultipleResults {
    MultipleResults {
        points: std::ptr::null_mut(),
        count: 0,
        capacity: 0,
    }
}
