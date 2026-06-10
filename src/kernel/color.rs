//! 单像素颜色比较内核（SSE + 标量），以及忽略色值对象。

use std::arch::x86_64::*;

use crate::types::Rgba;

/// 匹配时整体跳过的忽略色（chroma-key 透明占位色）。
///
/// 业务硬约束的单一判定点：父图像素 RGB 等于该色 ⟺ 该像素不参与匹配统计。
/// `FindBytesOptions` / `MatchParams` / `ToleranceParams` 共享本类型；
/// 标量判定走 `matches`，SIMD 广播走 `packed_rgb_i32`，调用侧不得手写逐字段比较。
#[derive(Copy, Clone)]
pub(crate) struct IgnoreColor {
    pub(crate) r: u8,
    pub(crate) g: u8,
    pub(crate) b: u8,
}

impl IgnoreColor {
    /// 像素 RGB 与忽略色逐通道相等。
    #[inline(always)]
    pub(crate) fn matches(self, r: u8, g: u8, b: u8) -> bool {
        r == self.r && g == self.g && b == self.b
    }

    /// 按 RGBA 像素内存排布打包成 i32（A 置 0），供 SIMD `set1_epi32` 广播。
    #[inline(always)]
    pub(crate) fn packed_rgb_i32(self) -> i32 {
        self.r as i32 | ((self.g as i32) << 8) | ((self.b as i32) << 16)
    }
}

/// # Safety
/// 调用方必须保证 `a` / `b` 指向有效的 `Rgba`。
#[target_feature(enable = "sse4.1", enable = "ssse3")]
pub(crate) unsafe fn color_equal_simd(a: *const Rgba, b: *const Rgba, error: i32) -> bool {
    let a_vals = _mm_set_epi32((*a).a as i32, (*a).r as i32, (*a).g as i32, (*a).b as i32);
    let b_vals = _mm_set_epi32((*b).a as i32, (*b).r as i32, (*b).g as i32, (*b).b as i32);
    let error_vals = _mm_set1_epi32(error);

    let diff = _mm_sub_epi32(a_vals, b_vals);
    let abs_diff = _mm_abs_epi32(diff);
    let cmp = _mm_cmpgt_epi32(abs_diff, error_vals);

    _mm_testz_si128(cmp, cmp) != 0
}

/// # Safety
/// 调用方必须保证 `a` / `b` 指向有效的 `Rgba`。
#[target_feature(enable = "sse4.1", enable = "ssse3")]
pub(crate) unsafe fn color_equal_rgb_simd(
    a: *const Rgba,
    b: *const Rgba,
    error_r: i32,
    error_g: i32,
    error_b: i32,
) -> bool {
    let a_vals = _mm_set_epi32(0, (*a).r as i32, (*a).g as i32, (*a).b as i32);
    let b_vals = _mm_set_epi32(0, (*b).r as i32, (*b).g as i32, (*b).b as i32);
    let error_vals = _mm_set_epi32(0, error_r, error_g, error_b);

    let diff = _mm_sub_epi32(a_vals, b_vals);
    let abs_diff = _mm_abs_epi32(diff);
    let cmp = _mm_cmpgt_epi32(abs_diff, error_vals);

    _mm_testz_si128(cmp, cmp) != 0
}

pub(crate) fn color_equal_standard(a: &Rgba, b: &Rgba, error: i32) -> bool {
    (a.r as i32 - b.r as i32).abs() <= error
        && (a.g as i32 - b.g as i32).abs() <= error
        && (a.b as i32 - b.b as i32).abs() <= error
        && (a.a as i32 - b.a as i32).abs() <= error
}

pub(crate) fn color_equal_rgb_standard(
    a: &Rgba,
    b: &Rgba,
    error_r: i32,
    error_g: i32,
    error_b: i32,
) -> bool {
    (a.r as i32 - b.r as i32).abs() <= error_r
        && (a.g as i32 - b.g as i32).abs() <= error_g
        && (a.b as i32 - b.b as i32).abs() <= error_b
}
