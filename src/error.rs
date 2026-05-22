//! 查找过程中的内部错误类型。
//!
//! `FindError` 只在 crate 内部流转——FFI 边界统一降级为 `Tuple::NOT_FOUND`
//! 或空 `MultipleResults`，不跨 ABI。

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FindError {
    #[error("图像数据指针为空")]
    NullPointer,
    #[error("无效的图像数据长度")]
    ZeroLength,
    #[error("无效的图像尺寸")]
    ZeroSize,
    #[error("子图像尺寸大于主图像 (sub={sub_x}x{sub_y}, par={par_x}x{par_y})")]
    SubLargerThanPar {
        sub_x: u32,
        sub_y: u32,
        par_x: u32,
        par_y: u32,
    },
    #[error("数据长度与图像尺寸不匹配 (expected={expected}, actual={actual})")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("区域越界")]
    RegionOutOfBounds,
}
