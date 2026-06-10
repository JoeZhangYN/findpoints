//! find* 路径的 criterion 基准。
//!
//! 跑法：`cargo bench`。Phase 3 前后各跑一次，criterion 自动给出 change %。

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use findpoints::{
    FindAllBytesInRegion, FindAllConfig, FindBytes, FindBytesInRegion, FindBytesWithTolerance,
    FindManyBytesInRegion, FreeMultipleResults, Region, SubImageRef, Tuple,
};

/// LCG 伪随机图像（噪声背景，使锚点色稀有）。
fn pseudo(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let mut s = seed;
    let n = (w * h * 4) as usize;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        v.push((s >> 24) as u8);
    }
    v
}

/// 低熵 LCG 图：每字节 `& mask` 量化到少量级别，使 sub[0] 锚点色高频出现，
/// 从而让 first-pixel 检查频繁通过、detailed match 大量触发（测 detailed 内核成本）。
fn pseudo_lowentropy(w: u32, h: u32, seed: u32, mask: u8) -> Vec<u8> {
    let mut s = seed;
    let n = (w * h * 4) as usize;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        v.push(((s >> 24) as u8) & mask);
    }
    v
}

fn embed(par: &mut [u8], par_w: u32, sub: &[u8], sub_w: u32, sub_h: u32, ox: u32, oy: u32) {
    for sy in 0..sub_h {
        for sx in 0..sub_w {
            let s = ((sy * sub_w + sx) * 4) as usize;
            let d = (((oy + sy) * par_w + (ox + sx)) * 4) as usize;
            par[d..d + 4].copy_from_slice(&sub[s..s + 4]);
        }
    }
}

fn benches(c: &mut Criterion) {
    let (pw, ph) = (800u32, 600u32);
    let (sw, sh) = (48u32, 48u32);

    let mut par = pseudo(pw, ph, 1);
    let sub = pseudo(sw, sh, 2);
    embed(&mut par, pw, &sub, sw, sh, 600, 440);
    let par_miss = pseudo(pw, ph, 9);

    c.bench_function("find_bytes_hit_800x600", |b| {
        b.iter(|| unsafe {
            FindBytes(
                black_box(par.as_ptr()), par.len(), Tuple { x: pw, y: ph },
                black_box(sub.as_ptr()), sub.len(), Tuple { x: sw, y: sh },
                1.0, 0, 0, 0,
            )
        })
    });

    c.bench_function("find_bytes_miss_800x600", |b| {
        b.iter(|| unsafe {
            FindBytes(
                black_box(par_miss.as_ptr()), par_miss.len(), Tuple { x: pw, y: ph },
                black_box(sub.as_ptr()), sub.len(), Tuple { x: sw, y: sh },
                1.0, 0, 0, 0,
            )
        })
    });

    c.bench_function("find_tolerance_hit_800x600", |b| {
        b.iter(|| unsafe {
            FindBytesWithTolerance(
                black_box(par.as_ptr()), par.len(), Tuple { x: pw, y: ph },
                black_box(sub.as_ptr()), sub.len(), Tuple { x: sw, y: sh },
                1.0, 0, 0, 0, 4,
            )
        })
    });

    // ===== 低熵背景：detailed match 大量触发，隔离 detailed 内核成本 =====
    // mask 0x80 → 每通道 2 级 → 8 色 → sub[0] 锚点色约 1/8 候选命中 first-pixel。
    // par/sub 不同 seed 且不 embed → 全 miss：first-pixel 命中后 detailed 必失败，
    // 走精确内核「逐通道 shuffle/比较」全程；与容差路径同场景对比 = F1 直接证据。
    let par_le = pseudo_lowentropy(pw, ph, 1, 0x80);
    let sub_le = pseudo_lowentropy(sw, sh, 2, 0x80);

    c.bench_function("find_bytes_lowentropy_miss_exact", |b| {
        b.iter(|| unsafe {
            FindBytes(
                black_box(par_le.as_ptr()), par_le.len(), Tuple { x: pw, y: ph },
                black_box(sub_le.as_ptr()), sub_le.len(), Tuple { x: sw, y: sh },
                1.0, 255, 255, 255,
            )
        })
    });

    c.bench_function("find_bytes_lowentropy_miss_tolerance", |b| {
        b.iter(|| unsafe {
            FindBytesWithTolerance(
                black_box(par_le.as_ptr()), par_le.len(), Tuple { x: pw, y: ph },
                black_box(sub_le.as_ptr()), sub_le.len(), Tuple { x: sw, y: sh },
                1.0, 255, 255, 255, 0,
            )
        })
    });

    c.bench_function("find_all_800x600", |b| {
        let region = Region { x: 0, y: 0, width: pw, height: ph };
        let cfg = FindAllConfig { max_results: 64, min_distance: 0, early_exit: false };
        b.iter(|| unsafe {
            let r = FindAllBytesInRegion(
                black_box(par.as_ptr()), par.len(), Tuple { x: pw, y: ph },
                black_box(sub.as_ptr()), sub.len(), Tuple { x: sw, y: sh },
                region, 1.0, 0, 0, 0, cfg,
            );
            FreeMultipleResults(r);
        })
    });

    // ===== 批量融合：22 物品图标小区域，融合 1 调用 vs N×单查（量化 per-call 开销摊销）=====
    let region_small = Region { x: 100, y: 80, width: 256, height: 128 };
    let (isw, ish) = (44u32, 44u32);
    let item_subs: Vec<Vec<u8>> = (0..22u32).map(|k| pseudo(isw, ish, 100 + k)).collect();
    let item_refs: Vec<SubImageRef> = item_subs
        .iter()
        .map(|s| SubImageRef { ptr: s.as_ptr(), len: s.len(), width: isw, height: ish })
        .collect();

    c.bench_function("find_many_22tpl_fused", |b| {
        let mut out = vec![Tuple { x: 0, y: 0 }; 22];
        b.iter(|| unsafe {
            FindManyBytesInRegion(
                black_box(par.as_ptr()), par.len(), Tuple { x: pw, y: ph },
                item_refs.as_ptr(), 22, region_small, 1.0, 0, 0, 0,
                out.as_mut_ptr(),
            );
        })
    });

    c.bench_function("find_many_22tpl_loop", |b| {
        b.iter(|| unsafe {
            for s in &item_subs {
                FindBytesInRegion(
                    black_box(par.as_ptr()), par.len(), Tuple { x: pw, y: ph },
                    s.as_ptr(), s.len(), Tuple { x: isw, y: ish },
                    region_small, 1.0, 0, 0, 0,
                );
            }
        })
    });
}

criterion_group!(g, benches);
criterion_main!(g);
