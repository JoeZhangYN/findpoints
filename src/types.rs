//! FFI ABI 数据类型。
//!
//! 本文件所有类型均 `#[repr(C)]`，其字段顺序与布局即与 C# 侧
//! `csharp/FindPoints/Native.cs` 的二进制契约。**修改字段顺序/类型 = 破坏 ABI。**

/// 坐标点，亦用作图像尺寸 (x=宽, y=高)。
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct Tuple {
    pub x: u32,
    pub y: u32,
}

impl Tuple {
    /// 未找到的哨兵坐标（一个正常图像不可能出现的坐标值）。
    pub const NOT_FOUND: Tuple = Tuple { x: 245760, y: 143640 };
}

/// RGBA 颜色。
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

/// 主图像上的矩形搜索区域。
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// 多点查找结果。`points` 由本库分配，调用方必须经 `FreeMultipleResults` 释放。
#[repr(C)]
pub struct MultipleResults {
    pub points: *mut Tuple,
    pub count: i32,
    pub capacity: i32,
}

/// 多点查找配置。
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FindAllConfig {
    pub max_results: i32,
    pub min_distance: i32,
    pub early_exit: bool,
}

/// 批量查找的单个子图引用（指向调用方拥有的只读像素内存）。
/// `FindManyBytesInRegion` 接受其数组，一次调用查多模板。
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SubImageRef {
    pub ptr: *const u8,
    pub len: usize,
    pub width: u32,
    pub height: u32,
}
