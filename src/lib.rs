//! findpoints —— 暴力模板匹配库（SIMD + rayon），通过 FFI 暴露给 C#。
//!
//! 在大图 `par` 中搜索小图 `sub` 的位置，用于屏幕截图找图标 / 色块。
//!
//! ## 模块边界（拆分轴 = 变更轴）
//!
//! - `types`  —— `#[repr(C)]` ABI 数据类型；改布局动这里
//! - `error`  —— 内部错误类型（不跨 FFI）
//! - `cpu`    —— 运行时 SIMD 特性检测
//! - `image`  —— 裸指针 → 安全图像对的校验闸口
//! - `kernel` —— SIMD 匹配内核（精确 / 容差 / 颜色）；改 SIMD 实现动这里
//! - `search` —— 并行查找编排
//! - `ffi`    —— `#[no_mangle] extern "C"` 导出函数；改 ABI 动这里

mod cpu;
mod error;
mod ffi;
mod image;
mod kernel;
mod search;
mod types;

#[cfg(test)]
mod tests;

pub use cpu::CpuFeatures;
pub use error::FindError;
pub use ffi::*;
pub use types::*;
