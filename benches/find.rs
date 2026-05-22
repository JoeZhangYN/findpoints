//! find* 路径的 criterion 基准。
//!
//! 跑法：`cargo bench`。Phase 3 前后各跑一次，criterion 自动给出 change %。

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use findpoints::{
    FindAllBytesInRegion, FindAllConfig, FindBytes, FindBytesWithTolerance, FreeMultipleResults,
    Region, Tuple,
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
}

criterion_group!(g, benches);
criterion_main!(g);
