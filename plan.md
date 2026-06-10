# findpoints 优化重构计划 v2

> 生成日期：2026-05-22
> 基线实测：`cargo test` 27/27 全绿；`cargo clippy --all-targets -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic -W clippy::redundant_clone` **7 errors**
> 上一版 `plan.md`（2026-04-15 整改计划）内容已全部落地（git d52ae56..f788420），本文件替换之。

---

## 共同前提

- **意图**：在不破坏 FFI ABI 的前提下，把单文件 1534 行的暴力模板匹配库重构为**高内聚模块结构**，修正三个正确性问题，做 SIMD/并行常数优化，并引入**稀有锚点 + 两阶段扫描**把算法复杂度从 `O(par×sub)` 量级压下来。
- **用户指定优先级**：③ 正确性 → ② SIMD 微优化 → ① 算法重构，整体高内聚。
- **硬约束**：
  - **FFI ABI 不变**：7 个 `#[no_mangle] extern "C"` 函数签名（参数顺序/类型/返回值）与全部 `#[repr(C)]` 类型布局保持兼容，C# 侧 `csharp/FindPoints/Native.cs` 零修改。
  - 禁 `.unwrap()` / `.expect()` / `panic!`（生产代码）；禁 `Result::unwrap_or_else`（`clippy.toml` disallowed-methods）。
  - 保留 AVX512 / AVX2 / scalar 三档运行时分派。
  - 错误类型用 `thiserror`。
  - 算法重构**不得改变可观察语义**：两阶段结果集必须与暴力扫描逐元素一致（proptest 对拍保证）。
- **成功判据**：
  1. `cargo clippy --all-targets -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic -W clippy::redundant_clone` → **0 errors**（基线 7）。
  2. `cargo test --release` 全绿（27 现有 + 新增 ≈ 12~15）。
  3. C# 侧不改即可 `dotnet build` + 运行 `Program.cs`。
  4. criterion 基准：典型场景（全屏 par 找小图标 sub）精确路径有可测量提速；任一场景不退化 > 5%。
- **不做什么**：
  - 不改 FFI 导出函数签名 / `#[repr(C)]` 布局。
  - 不引入 `async` / tokio。
  - 不上完整六边形架构 —— 此库是纯计算 **functional core**，模块化即可，不为抽象造 trait/port。

---

## P0 设计期约束面板

1. **类型设计**：`MatchParams` / `ToleranceParams` / `ImagePair` 维持内部结构体（非 `repr(C)`）；新增 `Anchor { offset_in_sub: (u32,u32), rgb: (u8,u8,u8) }`、`Candidate(u32,u32)` newtype 把"锚点位置 vs sub 左上角位置"的换算不变量上移到类型层。
2. **副作用显式化**：所有内核函数维持 `unsafe fn`（FFI 指针解引用 + `target_feature`）；新增 pub fn 仅 `error.rs` 的 `FindError`，无 async / 全局可变状态（`CPU_FEATURES` 仍为 `LazyLock` 只读）。
3. **管道设计**：复用现有装配点 —— `find_bytes_core` / `find_all_bytes_core` 作为编排入口；两阶段扫描作为其内部可选前置 pass，不新增 FFI 入口。
4. **抽象决策**：不新建 trait。SIMD 三档维持独立 `unsafe fn` + `dispatch_*` 运行时选择（trait object 有 vtable 开销，泛型单态化需把 dispatch 上移到顶层，收益不抵改动）。模块拆分是物理边界（内聚），非抽象。
5. **错误链路**：`FindError` 只在内部流转；FFI 边界维持 `Err(_) => NOT_FOUND / empty_multiple_results()`（改 error-code 出参会破 ABI，列为未来方向）。
6. **SSOT 与不变量归位**：`Tuple::NOT_FOUND = {245760,143640}` sentinel 维持（改需破 ABI）；`MultipleResults` 内存所有权 SSOT = `ffi.rs`（唯一 `forget` / `from_raw_parts` 处）。
7. **数据演化**：无持久化 schema，不涉及。

---

## Phase 0 — 高内聚模块拆分（纯代码移动，行为零变化）

当前 `src/lib.rs` 单文件 1534 行焊死 6 个 bounded context。在单文件上做后续 3 个 Phase 会让 diff 不可读 —— **先拆好结构，后续每步 diff 才聚焦**。本 Phase 只移动代码，不改逻辑。

目标结构（每文件 ELOC 目标 ≤200）：

```
src/
  lib.rs        composition root：mod 声明 + pub use 重导出，零业务
  error.rs      FindError
  types.rs      #[repr(C)] 数据类型：Tuple / Rgba / Region / MultipleResults / FindAllConfig
  ffi.rs        7 个 #[no_mangle] extern "C" 函数 + MultipleResults 内存交接（唯一 forget/from_raw_parts）
  cpu.rs        CpuFeatures + detect + CPU_FEATURES LazyLock
  image.rs      ImagePair + from_raw 校验 + build_match_params + resolve_scan_range
  search.rs     find_bytes_core / find_all_bytes_core 并行编排
  kernel/
    mod.rs      MatchParams / ToleranceParams + 公共 helper(first_pixel_fast_check / finalize_match) + dispatch_detailed_match
    exact.rs    perform_detailed_match_avx512 / _avx2 / _standard
    tolerance.rs perform_detailed_match_tolerance + color_match_with_tolerance
    color.rs    color_equal* / color_equal_rgb* 的 SIMD + 标量
```

- 拆分轴 = 变更轴：改 ABI 布局只动 `types.rs`，改导出函数只动 `ffi.rs`，改 SIMD 实现只动 `kernel/`。
- `#[no_mangle]` 导出符号名与模块路径无关，移动后导出表不变。
- **验证**：`cargo test` 仍 27/27；`dumpbin /exports`（或 `nm -D`）对比 `.dll` 导出符号与移动前一致。clippy 此时仍 7 errors（未修，Phase 1 处理）。

**Commit C0**：`refactor: 拆分单文件为高内聚模块（行为不变）`

---

## Phase 1 — 正确性修复（对应分析 ③）

### 1a. strip 边界重叠 → 重复点

`find_all_bytes_core` 中 strip N 的内层 `j` 上界为 `strip_start + strip_height`，strip N+1 下界也是 `strip_start + strip_height` —— **同一行被两个 strip 各扫一次**。`min_distance=0` 时不去重 → 输出重复点。

- 修复：strip 的 `j` 范围改为半开区间不相交（`strip_start_y .. strip_start_y + strip_height`，最后一 strip 收口到 `region_end_y - sub_y` 含端点）。
- 测试：`find_all_no_duplicate_at_strip_boundary` —— 在 strip 边界行（`y = strip_height`）放一个匹配，`min_distance=0`，断言 `count == 1`。

### 1b. `find_all_bytes_core` 收集逻辑重写：`Mutex<Vec>` → rayon `fold`/`reduce` 无锁

此项是**一处重写同时解决四件事**（收集逻辑是共同载体，拆开做要改两遍）：

- 消除 3 处 `lock().unwrap_or_else(...)` → clippy `disallowed_methods` 6 errors 归零。
- `min_distance` 去重移到**合并后单线程**执行，按 `(y, x)` 确定顺序遍历 → 结果**确定**（修非确定性）。
- `max_results` 改为**硬上限**：合并后按确定顺序截断（参数名 `maxResults` 与 C# 包装均暗示硬上限语义）。
- 并行段全程无锁（本属分析 ② ⑥，载体相同合并做）。

实现：每个 rayon strip `fold` 进 thread-local `Vec<Tuple>`，`reduce` 拼接；`early_exit` 仍用 `AtomicI32` 计数做提前返回。

> 语义变化（预期、需 ExitPlanMode 确认）：① `min_distance=0` 不再有重复点；② `early_exit=false` 时结果按 `max_results` 截断（原先不截断）；③ 去重结果变确定。三者均为缺陷修复方向。

测试：`find_all_max_results_hard_cap`、`find_all_min_distance_deterministic`（同输入跑 5 次结果相等）。

### 1c. `too_many_arguments` @ 测试 helper

`embed_image_into`（tests mod，8 参数）→ 包 `EmbedSpec` 结构体，或就近 `#[allow(clippy::too_many_arguments)]`（测试代码，`clippy.toml` 认可测试豁免）。

**Phase 1 结束门控**：clippy **7 → 0**；`cargo test` 全绿 + 新增 ≈ 4 测试。

**Commit C1**：`fix: 修正 strip 重叠重复点 + find_all 收集逻辑确定化`
**Commit C2**：`fix: 测试 helper 参数收敛 + clippy 门控归零`

---

## Phase 2 — SIMD / 并行微优化（对应分析 ②）

> 分析 ⑥（Mutex→reduce）已在 Phase 1 1b 完成，本 Phase 不重复。

### 2a. 循环不变量外提

`kernel/exact.rs`：`perform_detailed_match_avx512` 的 3 个 `_mm512_set_epi8` shuffle 常量当前在四层循环最内层 `for vec_idx` 重建；AVX2 的 `_mm256_set1_epi32(0xFF)` 同理。提到函数顶部（或 `const`）。
> LLVM LICM **可能**已外提 —— 改动前 `cargo rustc --release -- --emit asm` 确认；无论如何源码层放最内层是反模式，手动外提零风险且改善可读性。

### 2b. 容差路径 SIMD 化

`kernel/tolerance.rs` 的 `perform_detailed_match_tolerance` 当前纯标量。加 AVX2/AVX512 内核：
- `abs_diff(a,b) = _mm256_subs_epu8(a,b) | _mm256_subs_epu8(b,a)`（饱和减双向取或）。
- `_mm256_subs_epu8(abs_diff, tol_broadcast)` 结果为 0 ⇔ `abs_diff ≤ tol`。
- 维持标量 fallback；`dispatch_detailed_match_tolerance` 按 `CPU_FEATURES` 选择。
- 测试 `tolerance_simd_matches_scalar`：随机图像 SIMD 与标量路径**逐结果对拍**。

### 2c. `find_bytes_core` 并行方向：按列 → 按行

当前 `(start_x..=end_x).into_par_iter()` 按列并行；图像行优先存储，按列并行 task 跳跃访存。改 `(start_y..=end_y).into_par_iter()`，行内连续访存改善 cache 命中。`find_map_any` 语义不受影响（不承诺具体返回哪个匹配点；现有测试均为唯一匹配）。
> 标注：Phase 3 两阶段落地后并行结构改为"按候选并行"，本项会被自然覆盖 —— Phase 2 先做轻量版以独立验证 cache 收益。

**Phase 2 结束门控**：clippy 0；`cargo test` 全绿（行为不变，对拍测试保证）。

**Commit C3**：`perf: SIMD 循环不变量外提`
**Commit C4**：`perf: 容差路径 SIMD 化 + SIMD/标量对拍测试`
**Commit C5**：`perf: find_bytes 并行改按行以改善 cache locality`

---

## Phase 3 — 算法重构：稀有锚点 + 两阶段扫描（对应分析 ①）

当前对 `par_pixels` 个候选逐个 `detailed_match`。锚点固定为 `sub[0]`，若该像素是常见背景色则过滤失效。

### 3a. 引入 criterion 基准（先建，防退化基线）

`Cargo.toml` 加 `[dev-dependencies] criterion = "0.5"` + `[[bench]]`。`benches/find.rs` 覆盖：精确 / 容差 / find_all 三路径 ×（大 par 小 sub、稀疏锚点、稠密锚点退化）场景。先在 Phase 2 完成态跑出基线数。

### 3b. `anchor.rs` — 稀有锚点选择

- 对 `sub` 采样 K（≈16）个候选像素（角点 + 网格采样）。
- 对每个候选色在 `par` 中 SIMD 计数出现次数，带阈值早停（超过 `par_pixels/4` 即放弃该候选）。
- 选出现次数最少者为 `Anchor`，记录其 `offset_in_sub`。
- 全部候选都过密 → 返回 `None`。

### 3c. 两阶段 search + 自适应 fallback

- `Anchor` 选中 → **Pass 1** 再扫 `par` 收集锚点色全部位置（SIMD，类 `memchr` 思路）→ `Vec<Candidate>`；**Pass 2** `candidates.into_par_iter()` 验证，候选位置经 `offset_in_sub` 换算回 sub 左上角坐标 + 边界检查后调既有 `dispatch_detailed_match`。
- `Anchor` 为 `None`（图像过于均匀）→ **fallback** 退回 Phase 2 的暴力全扫，保证不退化。
- 两阶段对精确路径与容差路径均适用。

### 3d. proptest 对拍（零语义变化保证）

`prop_two_phase_equals_bruteforce`：随机 par/sub，断言两阶段 `FindBytes` 结果 == 强制暴力路径结果（同一坐标或同为 NOT_FOUND）。`find_all` 同理对拍结果集。

### 3e. criterion 复测

对比 3a 基线，确认典型场景提速、无场景退化 > 5%。结果记入 commit message。

**Phase 3 结束门控**：clippy 0；`cargo test` 全绿；criterion 达标。

**Commit C6**：`test: 引入 criterion 基准`
**Commit C7**：`perf: 稀有锚点 + 两阶段扫描/验证 + 暴力 fallback`
**Commit C8**：`test: 两阶段 vs 暴力 proptest 对拍 + 基准复测`

---

## 验证门控（每 Phase 结束必跑）

```bash
cargo clippy --all-targets -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic -W clippy::redundant_clone
cargo test --release
cargo build --release   # 产出 dll，Phase 0 后比对导出符号表
```

Phase 3 额外：`cargo bench`。

---

## 风险与回滚

| 风险 | 缓解 |
|---|---|
| Phase 0 移动代码破坏 dll 导出符号 | `dumpbin /exports` 比对；`#[no_mangle]` 与模块路径无关，理论安全 |
| 容差 SIMD 饱和减边界错误 | SIMD↔标量逐结果对拍测试（2b） |
| 两阶段算法在均匀图像上退化 | 自适应 fallback 退回暴力；criterion 稠密场景用例防退化 |
| 两阶段引入语义漂移 | proptest 对拍暴力结果集（3d），不一致即 fail |
| Phase 1 语义变化影响现有调用方 | 三处变化均为缺陷修复；ExitPlanMode 审批确认无人依赖旧行为 |

每个 commit 自成可编译可测；门控失败不推进下一 commit。

---

## 执行结果（2026-05-22 实测）

| 阶段 | 结果 | commit |
|---|---|---|
| Phase 0 模块拆分 | ✅ 单文件拆为 11 文件高内聚结构，行为不变 | cb5cdc2 / 60bab2a |
| Phase 1 正确性 | ✅ strip 重叠 / 非确定 / max_results 三问题修复，clippy 7→0 | 86267eb |
| Phase 2 SIMD 微优化 | ✅ 常量外提 + 容差 SIMD 化（三档对拍）+ 并行按行 | 11380fd / 4f7c6d0 / e225e62 |
| Phase 3 criterion 基准 | ✅ benches/find.rs | 48ac715 |
| **Phase 3 两阶段算法** | ❌ **经 criterion 实测否决并回退** | — |

### Phase 3 两阶段算法否决记录

两阶段（稀有锚点 + Pass 1 收集候选 + Pass 2 验证）正确性通过（proptest 对拍
两阶段结果集 == 暴力结果集），但 criterion 实测 `find_bytes` **+1463%**（慢约
15×），属严重负优化，已回退（代码未进入提交历史）。

**根因**：`first_pixel_fast_check` 本身已是「内联在扫描里的锚点过滤」——只要
`sub[0]` 在主图中稀有（噪声 / 复杂背景下几乎总成立），暴力扫描中绝大多数候选
在 first-pixel 检查处即秒退，暴力本质已是 **O(par) 的并行扫描**（实测 ~86 µs）。
两阶段的 `pick_rare_anchor` + `collect_candidates` 是两遍单线程全扫主图，固定
开销 ~1.3 ms，远超整个 16 核并行暴力。

初版分析①「暴力是 O(par×sub)」的前提**错误**——它忽略了 first-pixel 剪枝的
实际效果。两阶段仅在 `sub[0]` 恰为常见色（first-pixel 失效）时才可能有利，
而那种情况的正确解法是改进 SIMD 内核的内联锚点选择，而非外挂 Pass；但选稀有
锚点必须预扫主图，开销 ≥ 暴力本身——构成死结。故 Phase 3 算法重构部分否决。

---

## 增补优化 round（2026-06-09 实测，机器 AMD Ryzen 9 9950X3D / Zen5 AVX-512）

> 方法论：科学调试——先建基线 + 线程扫描诊断瓶颈类型，再逐假设实测；性能主张
> 一律过 criterion，不凭直觉（Phase 3 翻车的延续）。**ABI 全程不变**（`ffi.rs` /
> `types.rs` 零改动，dumpbin 导出表 8 符号一致），C# 侧零源码修改。

### 诊断结论（推翻初判）

线程扫描实测 `find_bytes_miss`：单线程 1513 µs（1.27 GB/s，远低于 DDR5 带宽）
= **纯计算 bound**；1→4 线程近线性。即「scan 主导」场景的瓶颈是**每候选一次
非内联 `#[target_feature]` 调用 + 标量首像素读**，不是 SIMD 算力。

低熵（detailed 频繁触发）A/B：精确内核（逐通道 shuffle）反比整像素容差内核
**快 3.2×**——因精确内核有早退剪枝、容差内核没有。**故初版 F1（重写精确内核为
整像素）证伪撤销**（会丢掉正在起作用的剪枝结构）。

### 落地两项

| 项 | 内容 | commit |
|---|---|---|
| **F3 容差早退剪枝** | `kernel/tolerance.rs` 三档加 `matched+remaining<min→return false`（对齐精确内核），detailed 频繁场景 ~3.4–4.8× | — |
| **F4 内联 SIMD first-pixel 预筛** | 行内一次比 16(AVX512)/8(AVX2) 个候选出命中 mask，只对置位 bit 调 detailed；铺到 `find_bytes`(精确单点) + `find_all`(collect 变体) + 容差路径(范围比对预筛)。**拆桥删** `dispatch_detailed_match` / `perform_detailed_match_tolerance` 旧逐候选 dispatcher | — |

### 实测加速（原 Phase 2 基线 → F3+F4，T=16 / 峰值 T=1）

| 路径 | T=16 | 峰值 T=1 |
|---|---|---|
| find_bytes_miss | 152→26.7 µs（5.7×） | 1513→27 µs（**56×**） |
| find_bytes_hit | 101→17.1 µs（5.9×） | — |
| find_tolerance_hit | 88.6→16.5 µs（5.4×） | — |
| find_all | 145→27.2 µs（5.3×） | — |
| lowentropy_exact（实战域） | 375→103 µs（3.6×） | — |
| lowentropy_tolerance（实战域） | 1510→67 µs（**22×**） | 13.7ms→568 µs（24×） |

### 业务能力反退化验证（检测率）

形式论证：F4 预筛 mask 与 detailed 内核首行的 first-pixel 剔除**逐位等价**，
masked-out 候选正是 detailed 第一行就 reject 的——纯短路，不可能漏检/误报。
实测：3 条差分 proptest 各 256 例，把 F4 路径逐输入对**标量暴力参考**（精确单点
recall+precision / find_all 结果集逐元素 / 容差含 tol·rate<1）——全过。
`cargo test` 35/35，clippy 门控 0 error。附带补上原缺失的「精确/容差 SIMD 三档
vs 标量」对拍覆盖。

### 对 Phase 3 否决记录的修正

Phase 3 否决的是**外挂两遍预扫**方案；F4 走的正是该记录点名的「正确解法=改进
SIMD 内核的**内联**锚点选择」，并实测成功（scan 主导场景 56×）。故「构成死结」
的结论**仅对外挂 Pass 成立，对内联预筛不成立**——内联预筛把首像素剔除批量化、
不引入预扫固定开销，是 Phase 3 死结的正解。

### 部署

C# 源码零改动。需 `cargo build --release` 后将 `target/release/findpoints.dll`
拷至 `Dota2Simulator/Dota2Simulator/Infrastructure/Native/Libs/findpoints.dll`
（`CopyToOutputDirectory=Always`），重建 Dota2Simulator 即生效。

### 剩余未做（性价比低）

- F5：`find_all` 的 `min_distance` 去重 O(n²)，仅稠密匹配+去重场景值得。
- F6：`color_equal_simd` 单像素 SSE 大概率比标量慢，边角简化。
