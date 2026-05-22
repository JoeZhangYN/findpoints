use crate::*;

fn make_image(w: u32, h: u32, color: (u8, u8, u8, u8)) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        v.push(color.0);
        v.push(color.1);
        v.push(color.2);
        v.push(color.3);
    }
    v
}

// 测试便利 helper：8 参数无害；clippy 无 too_many_arguments 的 in-tests 配置项，故就近豁免。
#[allow(clippy::too_many_arguments)]
fn embed_image(
    par_w: u32, par_h: u32, bg: (u8, u8, u8, u8),
    sub: &[u8], sub_w: u32, sub_h: u32, ox: u32, oy: u32,
) -> Vec<u8> {
    let par = make_image(par_w, par_h, bg);
    embed_image_into(par, par_w, sub, sub_w, sub_h, ox, oy)
}

fn embed_image_into(
    mut par: Vec<u8>, par_w: u32,
    sub: &[u8], sub_w: u32, sub_h: u32, ox: u32, oy: u32,
) -> Vec<u8> {
    for sy in 0..sub_h {
        for sx in 0..sub_w {
            let src = ((sy * sub_w + sx) * 4) as usize;
            let dst = (((oy + sy) * par_w + (ox + sx)) * 4) as usize;
            par[dst] = sub[src];
            par[dst + 1] = sub[src + 1];
            par[dst + 2] = sub[src + 2];
            par[dst + 3] = sub[src + 3];
        }
    }
    par
}

fn is_not_found(t: Tuple) -> bool {
    t.x == Tuple::NOT_FOUND.x && t.y == Tuple::NOT_FOUND.y
}

// ---------- CPU 检测 ----------

#[test]
fn cpu_detection_does_not_panic() {
    let features = CpuFeatures::detect();
    // 任意组合都合法，确保无 panic
    let _ = features.has_avx2 || features.has_avx512;
}

// ---------- 输入校验 ----------

#[test]
fn find_bytes_null_pointer_returns_not_found() {
    let sub = make_image(4, 4, (255, 0, 0, 255));
    unsafe {
        let t = FindBytes(
            std::ptr::null(), 400, Tuple { x: 10, y: 10 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 0, 0, 0,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn find_bytes_zero_length_returns_not_found() {
    let par = make_image(10, 10, (0, 0, 0, 255));
    let sub = make_image(4, 4, (255, 0, 0, 255));
    unsafe {
        let t = FindBytes(
            par.as_ptr(), 0, Tuple { x: 10, y: 10 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 0, 0, 0,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn find_bytes_sub_larger_than_par_returns_not_found() {
    let par = make_image(4, 4, (0, 0, 0, 255));
    let sub = make_image(10, 10, (255, 0, 0, 255));
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len(), Tuple { x: 4, y: 4 },
            sub.as_ptr(), sub.len(), Tuple { x: 10, y: 10 },
            1.0, 0, 0, 0,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn find_bytes_length_mismatch_returns_not_found() {
    let par = make_image(10, 10, (0, 0, 0, 255));
    let sub = make_image(4, 4, (255, 0, 0, 255));
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len() - 4, Tuple { x: 10, y: 10 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 0, 0, 0,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn find_bytes_zero_size_returns_not_found() {
    let par = make_image(10, 10, (0, 0, 0, 255));
    let sub = make_image(4, 4, (255, 0, 0, 255));
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len(), Tuple { x: 0, y: 10 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 0, 0, 0,
        );
        assert!(is_not_found(t));
    }
}

// ---------- 精确匹配 ----------

#[test]
fn find_bytes_exact_match_top_left() {
    let sub = make_image(4, 4, (255, 0, 0, 255));
    let par = embed_image(20, 20, (0, 0, 0, 255), &sub, 4, 4, 0, 0);
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 128, 128, 128,
        );
        assert_eq!(t.x, 0);
        assert_eq!(t.y, 0);
    }
}

#[test]
fn find_bytes_exact_match_offset() {
    let sub = make_image(4, 4, (10, 20, 30, 255));
    let par = embed_image(20, 20, (200, 200, 200, 255), &sub, 4, 4, 7, 5);
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 128, 128, 128,
        );
        assert_eq!(t.x, 7);
        assert_eq!(t.y, 5);
    }
}

#[test]
fn find_bytes_exact_match_bottom_right() {
    let sub = make_image(4, 4, (10, 20, 30, 255));
    let par = embed_image(20, 20, (200, 200, 200, 255), &sub, 4, 4, 16, 16);
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 128, 128, 128,
        );
        assert_eq!(t.x, 16);
        assert_eq!(t.y, 16);
    }
}

#[test]
fn find_bytes_no_match_returns_not_found() {
    let par = make_image(20, 20, (0, 0, 0, 255));
    let sub = make_image(4, 4, (255, 0, 0, 255));
    unsafe {
        let t = FindBytes(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 128, 128, 128,
        );
        assert!(is_not_found(t));
    }
}

// ---------- Region ----------

#[test]
fn find_bytes_in_region_out_of_bounds() {
    let sub = make_image(4, 4, (10, 20, 30, 255));
    let par = embed_image(20, 20, (0, 0, 0, 255), &sub, 4, 4, 0, 0);
    let region = Region { x: 100, y: 100, width: 10, height: 10 };
    unsafe {
        let t = FindBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            region, 1.0, 128, 128, 128,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn find_bytes_in_region_too_small_for_sub() {
    let sub = make_image(5, 5, (10, 20, 30, 255));
    let par = embed_image(20, 20, (0, 0, 0, 255), &sub, 5, 5, 0, 0);
    let region = Region { x: 0, y: 0, width: 3, height: 10 };
    unsafe {
        let t = FindBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 5, y: 5 },
            region, 1.0, 128, 128, 128,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn find_bytes_in_region_restricts_search() {
    let sub = make_image(4, 4, (10, 20, 30, 255));
    let par = embed_image(40, 40, (0, 0, 0, 255), &sub, 4, 4, 2, 2);
    let region = Region { x: 0, y: 0, width: 10, height: 10 };
    unsafe {
        let t = FindBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 40, y: 40 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            region, 1.0, 128, 128, 128,
        );
        assert_eq!(t.x, 2);
        assert_eq!(t.y, 2);
    }
}

// ---------- 容差 ----------

#[test]
fn tolerance_boundary_exact() {
    let sub = make_image(4, 4, (100, 100, 100, 255));
    let par = embed_image(20, 20, (0, 0, 0, 255), &sub, 4, 4, 5, 5);
    unsafe {
        let t = FindBytesWithTolerance(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 200, 200, 200, 0,
        );
        assert_eq!(t.x, 5);
        assert_eq!(t.y, 5);
    }
}

#[test]
fn tolerance_allows_close_match() {
    let sub = make_image(4, 4, (100, 100, 100, 255));
    let approx = make_image(4, 4, (103, 98, 102, 255));
    let par = embed_image(20, 20, (200, 200, 200, 255), &approx, 4, 4, 3, 3);
    unsafe {
        let t = FindBytesWithTolerance(
            par.as_ptr(), par.len(), Tuple { x: 20, y: 20 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            1.0, 200, 200, 200, 5,
        );
        assert_eq!(t.x, 3);
        assert_eq!(t.y, 3);
    }
}

#[test]
fn tolerance_sub_larger_than_par_returns_not_found() {
    let par = make_image(4, 4, (0, 0, 0, 255));
    let sub = make_image(10, 10, (100, 100, 100, 255));
    unsafe {
        let t = FindBytesWithTolerance(
            par.as_ptr(), par.len(), Tuple { x: 4, y: 4 },
            sub.as_ptr(), sub.len(), Tuple { x: 10, y: 10 },
            1.0, 200, 200, 200, 5,
        );
        assert!(is_not_found(t));
    }
}

#[test]
fn tolerance_simd_matches_scalar() {
    // 容差三档（标量/AVX2/AVX512）对每个候选点逐结果对拍。
    use crate::image::ImagePair;
    use crate::kernel::tolerance::{
        perform_detailed_match_tolerance_avx2, perform_detailed_match_tolerance_avx512,
        perform_detailed_match_tolerance_standard, ToleranceParams,
    };

    fn pseudo_image(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let mut s = seed;
        let n = (w * h * 4) as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            v.push((s >> 24) as u8);
        }
        v
    }

    let feat = CpuFeatures::detect();
    let (par_w, par_h) = (37u32, 29u32);
    let (sub_w, sub_h) = (19u32, 7u32); // 19 像素 → AVX512 1 满块+3 尾, AVX2 2 满块+3 尾
    let mut par = pseudo_image(par_w, par_h, 0x1234_5678);
    // 塞入 ignore 像素，覆盖 SIMD 的 ignore 聚合路径。
    for k in (0..(par_w * par_h)).step_by(13) {
        let o = (k * 4) as usize;
        par[o] = 200;
        par[o + 1] = 200;
        par[o + 2] = 200;
    }
    let sub = pseudo_image(sub_w, sub_h, 0x9ABC_DEF0);

    unsafe {
        let imgs = ImagePair::from_raw(
            par.as_ptr(), par.len(), Tuple { x: par_w, y: par_h },
            sub.as_ptr(), sub.len(), Tuple { x: sub_w, y: sub_h },
        )
        .expect("有效图像对");

        for tol in [0i32, 8, 32, 128, 255] {
            let tp = ToleranceParams {
                ignore_r: 200, ignore_g: 200, ignore_b: 200,
                tolerance: tol,
                first_pixel_rgb: (sub[0], sub[1], sub[2]),
                min_match_pixels: (sub_w as usize * sub_h as usize) as f64 * 0.5,
            };
            for j in 0..=(par_h - sub_h) {
                for i in 0..=(par_w - sub_w) {
                    let scalar = perform_detailed_match_tolerance_standard(&imgs, i, j, &tp);
                    if feat.has_avx2 {
                        let v = perform_detailed_match_tolerance_avx2(&imgs, i, j, &tp);
                        assert_eq!(scalar, v, "AVX2≠标量 @ ({i},{j}) tol={tol}");
                    }
                    if feat.has_avx512 {
                        let v = perform_detailed_match_tolerance_avx512(&imgs, i, j, &tp);
                        assert_eq!(scalar, v, "AVX512≠标量 @ ({i},{j}) tol={tol}");
                    }
                }
            }
        }
    }
}

// ---------- FindAll ----------

#[test]
fn find_all_bytes_finds_multiple() {
    let sub = make_image(4, 4, (255, 0, 0, 255));
    let mut par = embed_image(40, 40, (0, 0, 0, 255), &sub, 4, 4, 2, 2);
    par = embed_image_into(par, 40, &sub, 4, 4, 20, 20);

    let region = Region { x: 0, y: 0, width: 40, height: 40 };
    let config = FindAllConfig { max_results: 10, min_distance: 0, early_exit: false };
    unsafe {
        let results = FindAllBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 40, y: 40 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            region, 1.0, 128, 128, 128, config,
        );
        assert!(results.count >= 2, "expected >= 2 matches, got {}", results.count);
        FreeMultipleResults(results);
    }
}

#[test]
fn find_all_bytes_min_distance_enforced() {
    let sub = make_image(4, 4, (255, 0, 0, 255));
    let mut par = embed_image(40, 40, (0, 0, 0, 255), &sub, 4, 4, 2, 2);
    par = embed_image_into(par, 40, &sub, 4, 4, 5, 5);
    par = embed_image_into(par, 40, &sub, 4, 4, 30, 30);

    let region = Region { x: 0, y: 0, width: 40, height: 40 };
    let config = FindAllConfig { max_results: 20, min_distance: 10, early_exit: false };
    unsafe {
        let results = FindAllBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 40, y: 40 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            region, 1.0, 128, 128, 128, config,
        );
        let slice = std::slice::from_raw_parts(results.points, results.count as usize).to_vec();
        FreeMultipleResults(results);

        for a in 0..slice.len() {
            for b in (a + 1)..slice.len() {
                let dx = (slice[a].x as i32 - slice[b].x as i32).abs();
                let dy = (slice[a].y as i32 - slice[b].y as i32).abs();
                assert!(
                    dx >= 10 || dy >= 10,
                    "points {:?} and {:?} violate min_distance",
                    slice[a], slice[b]
                );
            }
        }
    }
}

#[test]
fn find_all_bytes_null_pointer_returns_empty() {
    let sub = make_image(4, 4, (255, 0, 0, 255));
    let region = Region { x: 0, y: 0, width: 40, height: 40 };
    let config = FindAllConfig { max_results: 10, min_distance: 0, early_exit: false };
    unsafe {
        let results = FindAllBytesInRegion(
            std::ptr::null(), 0, Tuple { x: 40, y: 40 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            region, 1.0, 128, 128, 128, config,
        );
        assert_eq!(results.count, 0);
        assert!(results.points.is_null());
    }
}

#[test]
fn find_all_no_duplicate_points_min_distance_zero() {
    // par 高度跨越旧 strip_height(50) 边界，在 y=50 放匹配点。
    // 旧 strip 方案会令该行被相邻两 strip 各扫一次 → 重复点；新方案按行无重叠。
    let sub = make_image(4, 4, (255, 0, 0, 255));
    let mut par = make_image(60, 120, (0, 0, 0, 255));
    par = embed_image_into(par, 60, &sub, 4, 4, 10, 10);
    par = embed_image_into(par, 60, &sub, 4, 4, 10, 50);
    par = embed_image_into(par, 60, &sub, 4, 4, 10, 90);
    let region = Region { x: 0, y: 0, width: 60, height: 120 };
    let config = FindAllConfig { max_results: 100, min_distance: 0, early_exit: false };
    unsafe {
        let results = FindAllBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 60, y: 120 },
            sub.as_ptr(), sub.len(), Tuple { x: 4, y: 4 },
            region, 1.0, 128, 128, 128, config,
        );
        let mut pts =
            std::slice::from_raw_parts(results.points, results.count as usize).to_vec();
        FreeMultipleResults(results);

        let total = pts.len();
        pts.sort_unstable_by_key(|p| (p.y, p.x));
        pts.dedup_by(|a, b| a.x == b.x && a.y == b.y);
        assert_eq!(pts.len(), total, "min_distance=0 时结果含重复点");
        assert!(pts.iter().any(|p| p.x == 10 && p.y == 50), "应找到 strip 边界处的匹配");
    }
}

#[test]
fn find_all_max_results_hard_cap() {
    // early_exit=false 时 max_results 仍须作硬上限截断。
    let sub = make_image(3, 3, (255, 0, 0, 255));
    let mut par = make_image(60, 60, (0, 0, 0, 255));
    for k in 0..5u32 {
        par = embed_image_into(par, 60, &sub, 3, 3, k * 10, k * 10);
    }
    let region = Region { x: 0, y: 0, width: 60, height: 60 };
    let config = FindAllConfig { max_results: 2, min_distance: 0, early_exit: false };
    unsafe {
        let results = FindAllBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 60, y: 60 },
            sub.as_ptr(), sub.len(), Tuple { x: 3, y: 3 },
            region, 1.0, 128, 128, 128, config,
        );
        let count = results.count;
        FreeMultipleResults(results);
        assert_eq!(count, 2, "max_results 未作硬上限，count={}", count);
    }
}

#[test]
fn find_all_min_distance_deterministic() {
    // 同输入多次运行，结果集逐元素一致（去重不再依赖并行发现顺序）。
    let sub = make_image(3, 3, (255, 0, 0, 255));
    let mut par = make_image(40, 40, (0, 0, 0, 255));
    for gy in 0..6u32 {
        for gx in 0..6u32 {
            par = embed_image_into(par, 40, &sub, 3, 3, gx * 5, gy * 5);
        }
    }
    let region = Region { x: 0, y: 0, width: 40, height: 40 };
    let config = FindAllConfig { max_results: 100, min_distance: 6, early_exit: false };
    let run = || unsafe {
        let results = FindAllBytesInRegion(
            par.as_ptr(), par.len(), Tuple { x: 40, y: 40 },
            sub.as_ptr(), sub.len(), Tuple { x: 3, y: 3 },
            region, 1.0, 128, 128, 128, config,
        );
        let v = std::slice::from_raw_parts(results.points, results.count as usize).to_vec();
        FreeMultipleResults(results);
        v
    };
    let first = run();
    assert!(!first.is_empty(), "应至少找到一些点");
    for _ in 0..4 {
        let again = run();
        assert_eq!(first.len(), again.len(), "结果数量在多次运行间不一致");
        for (a, b) in first.iter().zip(&again) {
            assert!(a.x == b.x && a.y == b.y, "结果在多次运行间不一致: {:?} vs {:?}", a, b);
        }
    }
}

// ---------- color_equal ----------

#[test]
fn color_equality_within_error() {
    let c1 = Rgba { r: 100, g: 150, b: 200, a: 255 };
    let c2 = Rgba { r: 102, g: 153, b: 198, a: 255 };
    unsafe {
        assert!(color_equal(&c1, &c2, 5));
        assert!(color_equal_rgb(&c1, &c2, 5, 5, 5));
    }
}

#[test]
fn color_inequality_beyond_error() {
    let c1 = Rgba { r: 100, g: 150, b: 200, a: 255 };
    let c2 = Rgba { r: 110, g: 160, b: 210, a: 255 };
    unsafe {
        assert!(!color_equal(&c1, &c2, 5));
        assert!(!color_equal_rgb(&c1, &c2, 5, 5, 5));
    }
}

#[test]
fn color_equal_checks_alpha() {
    let c1 = Rgba { r: 100, g: 100, b: 100, a: 255 };
    let c2 = Rgba { r: 100, g: 100, b: 100, a: 0 };
    unsafe {
        assert!(!color_equal(&c1, &c2, 5));
        assert!(color_equal_rgb(&c1, &c2, 5, 5, 5));
    }
}

#[test]
fn color_equal_null_returns_false() {
    let c = Rgba { r: 0, g: 0, b: 0, a: 0 };
    unsafe {
        assert!(!color_equal(std::ptr::null(), &c, 5));
        assert!(!color_equal(&c, std::ptr::null(), 5));
        assert!(!color_equal_rgb(std::ptr::null(), &c, 5, 5, 5));
    }
}

// ---------- proptest ----------
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_self_match_at_origin(
            w in 4u32..=20,
            h in 4u32..=20,
            r in 0u8..=255,
            g in 0u8..=255,
            b in 0u8..=255,
        ) {
            let img = make_image(w, h, (r, g, b, 255));
            let ignore = (r.wrapping_add(50), g.wrapping_add(50), b.wrapping_add(50));
            unsafe {
                let t = FindBytes(
                    img.as_ptr(), img.len(), Tuple { x: w, y: h },
                    img.as_ptr(), img.len(), Tuple { x: w, y: h },
                    1.0, ignore.0, ignore.1, ignore.2,
                );
                prop_assert_eq!(t.x, 0);
                prop_assert_eq!(t.y, 0);
            }
        }

        #[test]
        fn prop_color_equal_symmetric(
            r1 in 0u8..=255, g1 in 0u8..=255, b1 in 0u8..=255, a1 in 0u8..=255,
            r2 in 0u8..=255, g2 in 0u8..=255, b2 in 0u8..=255, a2 in 0u8..=255,
            err in 0u8..=255,
        ) {
            let c1 = Rgba { r: r1, g: g1, b: b1, a: a1 };
            let c2 = Rgba { r: r2, g: g2, b: b2, a: a2 };
            unsafe {
                let ab = color_equal(&c1, &c2, err);
                let ba = color_equal(&c2, &c1, err);
                prop_assert_eq!(ab, ba);
            }
        }

        #[test]
        fn prop_embedded_sub_found(
            par_w in 8u32..=24,
            par_h in 8u32..=24,
            sub_w in 2u32..=4,
            sub_h in 2u32..=4,
            ox_frac in 0u32..=10,
            oy_frac in 0u32..=10,
        ) {
            prop_assume!(sub_w < par_w && sub_h < par_h);
            let ox = ox_frac % (par_w - sub_w + 1);
            let oy = oy_frac % (par_h - sub_h + 1);
            let sub = make_image(sub_w, sub_h, (200, 50, 75, 255));
            let par = embed_image(par_w, par_h, (5, 5, 5, 255), &sub, sub_w, sub_h, ox, oy);
            unsafe {
                let t = FindBytes(
                    par.as_ptr(), par.len(), Tuple { x: par_w, y: par_h },
                    sub.as_ptr(), sub.len(), Tuple { x: sub_w, y: sub_h },
                    1.0, 128, 128, 128,
                );
                prop_assert!(!is_not_found(t));
            }
        }

        #[test]
        fn prop_find_all_respects_min_distance(
            min_dist in 1i32..=8,
        ) {
            let sub = make_image(3, 3, (255, 0, 0, 255));
            let mut par = make_image(40, 40, (0, 0, 0, 255));
            for gy in 0..5u32 {
                for gx in 0..5u32 {
                    par = embed_image_into(par, 40, &sub, 3, 3, gx * 7, gy * 7);
                }
            }
            let region = Region { x: 0, y: 0, width: 40, height: 40 };
            let config = FindAllConfig { max_results: 50, min_distance: min_dist, early_exit: false };
            unsafe {
                let results = FindAllBytesInRegion(
                    par.as_ptr(), par.len(), Tuple { x: 40, y: 40 },
                    sub.as_ptr(), sub.len(), Tuple { x: 3, y: 3 },
                    region, 1.0, 128, 128, 128, config,
                );
                let points = std::slice::from_raw_parts(results.points, results.count as usize).to_vec();
                FreeMultipleResults(results);

                for a in 0..points.len() {
                    for b in (a + 1)..points.len() {
                        let dx = (points[a].x as i32 - points[b].x as i32).abs();
                        let dy = (points[a].y as i32 - points[b].y as i32).abs();
                        prop_assert!(dx >= min_dist || dy >= min_dist);
                    }
                }
            }
        }
    }
}
