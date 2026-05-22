//! 裸 FFI 指针 → 安全图像对的校验闸口，以及扫描范围解析。
//!
//! `ImagePair::from_raw` 是裸指针进入安全 Rust 的唯一入口，集中做
//! 空指针 / 长度 / 尺寸校验。

use crate::error::FindError;
use crate::kernel::MatchParams;
use crate::types::{Region, Tuple};

/// 主图像 (numbers1/tup1) + 子图像 (numbers2/tup2) 的安全封装。
#[derive(Copy, Clone)]
pub(crate) struct ImagePair<'a> {
    pub(crate) numbers1: &'a [u8],
    pub(crate) numbers2: &'a [u8],
    pub(crate) tup1: Tuple,
    pub(crate) tup2: Tuple,
}

impl<'a> ImagePair<'a> {
    /// # Safety
    /// 调用方必须保证 n1/n2 指向至少 len1/len2 字节的只读内存，且在 `'a` 生命周期内有效。
    pub(crate) unsafe fn from_raw(
        n1: *const u8,
        len1: usize,
        tup1: Tuple,
        n2: *const u8,
        len2: usize,
        tup2: Tuple,
    ) -> Result<Self, FindError> {
        if n1.is_null() || n2.is_null() {
            return Err(FindError::NullPointer);
        }
        if len1 == 0 || len2 == 0 {
            return Err(FindError::ZeroLength);
        }
        if tup1.x == 0 || tup1.y == 0 || tup2.x == 0 || tup2.y == 0 {
            return Err(FindError::ZeroSize);
        }
        if tup2.x > tup1.x || tup2.y > tup1.y {
            return Err(FindError::SubLargerThanPar {
                sub_x: tup2.x,
                sub_y: tup2.y,
                par_x: tup1.x,
                par_y: tup1.y,
            });
        }
        let expected_len1 = (tup1.x as usize) * (tup1.y as usize) * 4;
        let expected_len2 = (tup2.x as usize) * (tup2.y as usize) * 4;
        if len1 != expected_len1 {
            return Err(FindError::LengthMismatch { expected: expected_len1, actual: len1 });
        }
        if len2 != expected_len2 {
            return Err(FindError::LengthMismatch { expected: expected_len2, actual: len2 });
        }
        Ok(Self {
            numbers1: std::slice::from_raw_parts(n1, len1),
            numbers2: std::slice::from_raw_parts(n2, len2),
            tup1,
            tup2,
        })
    }

    pub(crate) fn build_match_params(
        &self,
        match_rate: f64,
        ignore_r: u8,
        ignore_g: u8,
        ignore_b: u8,
    ) -> MatchParams {
        let total_pixels = (self.tup2.x as usize) * (self.tup2.y as usize);
        MatchParams {
            ignore_r,
            ignore_g,
            ignore_b,
            first_pixel_r: self.numbers2[0],
            first_pixel_g: self.numbers2[1],
            first_pixel_b: self.numbers2[2],
            total_pixels,
            min_match_pixels: (total_pixels as f64 * match_rate) as usize,
        }
    }
}

/// 在主图像上按区域与尺寸约束计算扫描范围。
/// 返回 (start_x, end_x, start_y, end_y)，其中 end_* 为最后一个可能的起点坐标（含）。
pub(crate) fn resolve_scan_range(
    par_x: u32,
    par_y: u32,
    sub_x: u32,
    sub_y: u32,
    region: Option<Region>,
) -> Result<(u32, u32, u32, u32), FindError> {
    match region {
        Some(reg) => {
            if reg.x >= par_x || reg.y >= par_y {
                return Err(FindError::RegionOutOfBounds);
            }
            let region_end_x = (reg.x + reg.width).min(par_x);
            let region_end_y = (reg.y + reg.height).min(par_y);
            if region_end_x < reg.x + sub_x || region_end_y < reg.y + sub_y {
                return Err(FindError::RegionOutOfBounds);
            }
            Ok((reg.x, region_end_x - sub_x, reg.y, region_end_y - sub_y))
        }
        None => Ok((0, par_x - sub_x, 0, par_y - sub_y)),
    }
}
