//! FFI 边界：`#[no_mangle] extern "C"` 导出函数 + `MultipleResults` 内存交接。
//!
//! 修改本文件任何函数签名或 `crate::types` 的布局 = 破坏 ABI，
//! C# 侧 `csharp/FindPoints/Native.cs` 必须同步。

use std::os::raw::c_double;

use crate::cpu::CPU_FEATURES;
use crate::image::ImagePair;
use crate::kernel::color::{
    color_equal_rgb_simd, color_equal_rgb_standard, color_equal_simd, color_equal_standard,
};
use crate::search::{empty_multiple_results, find_all_bytes_core, find_bytes_core, FindBytesOptions};
use crate::types::{FindAllConfig, MultipleResults, Region, Rgba, Tuple};

/// 统一的查找接口
///
/// # Safety
/// 调用方必须保证 n1/n2 指向至少 len1/len2 字节的只读内存。
#[no_mangle]
pub unsafe extern "C" fn FindBytes(
    n1: *const u8,
    len1: usize,
    tup1: Tuple,
    n2: *const u8,
    len2: usize,
    tup2: Tuple,
    match_rate: c_double,
    ignore_r: u8,
    ignore_g: u8,
    ignore_b: u8,
) -> Tuple {
    let imgs = match ImagePair::from_raw(n1, len1, tup1, n2, len2, tup2) {
        Ok(p) => p,
        Err(_) => return Tuple::NOT_FOUND,
    };
    let opts = FindBytesOptions {
        match_rate, ignore_r, ignore_g, ignore_b,
        tolerance: None, region: None,
    };
    find_bytes_core(&imgs, &opts)
}

/// 带容差的查找接口
///
/// # Safety
/// 见 `FindBytes`。
#[no_mangle]
pub unsafe extern "C" fn FindBytesWithTolerance(
    n1: *const u8,
    len1: usize,
    tup1: Tuple,
    n2: *const u8,
    len2: usize,
    tup2: Tuple,
    match_rate: c_double,
    ignore_r: u8,
    ignore_g: u8,
    ignore_b: u8,
    tolerance: u8,
) -> Tuple {
    let imgs = match ImagePair::from_raw(n1, len1, tup1, n2, len2, tup2) {
        Ok(p) => p,
        Err(_) => return Tuple::NOT_FOUND,
    };
    let opts = FindBytesOptions {
        match_rate, ignore_r, ignore_g, ignore_b,
        tolerance: Some(tolerance), region: None,
    };
    find_bytes_core(&imgs, &opts)
}

/// 区域查找接口
///
/// # Safety
/// 见 `FindBytes`。
#[no_mangle]
pub unsafe extern "C" fn FindBytesInRegion(
    n1: *const u8,
    len1: usize,
    tup1: Tuple,
    n2: *const u8,
    len2: usize,
    tup2: Tuple,
    region: Region,
    match_rate: c_double,
    ignore_r: u8,
    ignore_g: u8,
    ignore_b: u8,
) -> Tuple {
    let imgs = match ImagePair::from_raw(n1, len1, tup1, n2, len2, tup2) {
        Ok(p) => p,
        Err(_) => return Tuple::NOT_FOUND,
    };
    let opts = FindBytesOptions {
        match_rate, ignore_r, ignore_g, ignore_b,
        tolerance: None, region: Some(region),
    };
    find_bytes_core(&imgs, &opts)
}

/// 查找所有匹配
///
/// # Safety
/// 见 `FindBytes`。返回的 `MultipleResults.points` 必须通过 `FreeMultipleResults` 释放。
#[no_mangle]
pub unsafe extern "C" fn FindAllBytesInRegion(
    n1: *const u8,
    len1: usize,
    tup1: Tuple,
    n2: *const u8,
    len2: usize,
    tup2: Tuple,
    region: Region,
    match_rate: c_double,
    ignore_r: u8,
    ignore_g: u8,
    ignore_b: u8,
    config: FindAllConfig,
) -> MultipleResults {
    let imgs = match ImagePair::from_raw(n1, len1, tup1, n2, len2, tup2) {
        Ok(p) => p,
        Err(_) => return empty_multiple_results(),
    };
    let opts = FindBytesOptions {
        match_rate, ignore_r, ignore_g, ignore_b,
        tolerance: None, region: Some(region),
    };
    find_all_bytes_core(&imgs, region, &opts, config)
}

/// 释放 `FindAllBytesInRegion` 返回的内存。
///
/// # Safety
/// `results` 必须来自本库的 `FindAllBytesInRegion`，且未被释放过。
#[no_mangle]
pub unsafe extern "C" fn FreeMultipleResults(results: MultipleResults) {
    if !results.points.is_null() && results.capacity > 0 {
        let _ = Vec::from_raw_parts(
            results.points,
            results.count as usize,
            results.capacity as usize,
        );
    }
}

/// 创建 RGBA 颜色
#[no_mangle]
pub extern "C" fn rgba_new(r: u8, g: u8, b: u8, a: u8) -> Rgba {
    Rgba { r, g, b, a }
}

/// 颜色比较（RGBA 全部通道）
///
/// # Safety
/// 调用方必须保证 `color_a` / `color_b` 指向有效的 `Rgba`。
#[no_mangle]
pub unsafe extern "C" fn color_equal(
    color_a: *const Rgba,
    color_b: *const Rgba,
    error_range: u8,
) -> bool {
    if color_a.is_null() || color_b.is_null() {
        return false;
    }
    if CPU_FEATURES.has_avx2 || CPU_FEATURES.has_avx512 {
        color_equal_simd(color_a, color_b, error_range as i32)
    } else {
        color_equal_standard(&*color_a, &*color_b, error_range as i32)
    }
}

/// RGB 颜色比较（忽略 alpha）
///
/// # Safety
/// 调用方必须保证 `color_a` / `color_b` 指向有效的 `Rgba`。
#[no_mangle]
pub unsafe extern "C" fn color_equal_rgb(
    color_a: *const Rgba,
    color_b: *const Rgba,
    error_r: u8,
    error_g: u8,
    error_b: u8,
) -> bool {
    if color_a.is_null() || color_b.is_null() {
        return false;
    }
    if CPU_FEATURES.has_avx2 || CPU_FEATURES.has_avx512 {
        color_equal_rgb_simd(color_a, color_b, error_r as i32, error_g as i32, error_b as i32)
    } else {
        color_equal_rgb_standard(
            &*color_a, &*color_b,
            error_r as i32, error_g as i32, error_b as i32,
        )
    }
}
