//! 运行时 CPU SIMD 特性检测。
//!
//! `CPU_FEATURES` 是进程级只读单例，匹配内核据此分派 AVX512 / AVX2 / 标量实现。

use std::sync::LazyLock;

pub struct CpuFeatures {
    pub has_avx512: bool,
    pub has_avx2: bool,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                return Self { has_avx512: true, has_avx2: true };
            }
            if is_x86_feature_detected!("avx2") {
                return Self { has_avx512: false, has_avx2: true };
            }
        }
        Self { has_avx512: false, has_avx2: false }
    }
}

pub(crate) static CPU_FEATURES: LazyLock<CpuFeatures> = LazyLock::new(CpuFeatures::detect);
