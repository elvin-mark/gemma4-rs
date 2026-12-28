//! High-performance multi-threaded CPU kernels with a persistent zero-dependency thread pool
//! and runtime-dispatched AVX2+FMA(+F16C) SIMD direct quantized GEMV/GEMM
//! (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::formats::gguf::{dequantize_row, GgmlType};
use crate::formats::safetensors::f16_to_f32;

/// Detect physical CPU core count (avoiding SMT hyperthread contention on memory-bound GEMV),
/// bounded by `available_parallelism()` so `taskset` / cgroup limits are always respected.
pub fn default_cpu_threads() -> usize {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut cores = std::collections::HashSet::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if let Some(rest) = s.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        let topo = entry.path().join("topology");
                        if let (Ok(pkg), Ok(core)) = (
                            std::fs::read_to_string(topo.join("physical_package_id")),
                            std::fs::read_to_string(topo.join("core_id")),
                        ) {
                            cores.insert((pkg.trim().to_string(), core.trim().to_string()));
                        }
                    }
                }
            }
            if !cores.is_empty() {
                return cores.len().min(avail).max(1);
            }
        }
    }
    avail
}

// ============================================================================
// Persistent Zero-Dependency Thread Pool (lock-free & futex-free hot path)
// ============================================================================

#[derive(Clone, Copy)]
struct PoolTask {
    func: *const (dyn Fn(usize) + Sync),
    num_tasks: usize,
}

// SAFETY: `PoolTask` is written by the caller under `dispatch_lock` BEFORE
// `gen_and_active.store(..., SeqCst)` and is ONLY read by workers `0..active_workers`
// for that exact generation while `PoolWaitGuard` blocks until `remaining == 0`.
unsafe impl Send for PoolTask {}
unsafe impl Sync for PoolTask {}

#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Packs `(generation << 16) | active_workers` so inactive workers never touch `PoolShared::task`
/// or `remaining` and can never race with a subsequent generation overwriting `task`.
#[inline]
fn pack_gen_active(gen: u64, active_workers: usize) -> u64 {
    (gen << 16) | (active_workers as u64 & 0xFFFF)
}

#[inline]
fn unpack_gen_active(state: u64) -> (u64, usize) {
    (state >> 16, (state & 0xFFFF) as usize)
}

struct PoolShared {
    gen_and_active: CachePadded<AtomicU64>,
    next_task: CachePadded<AtomicUsize>,
    remaining: CachePadded<AtomicUsize>,
    parked_workers: CachePadded<AtomicUsize>,
    caller_parked: CachePadded<AtomicBool>,
    has_panic: AtomicBool,
    task: UnsafeCell<PoolTask>,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    worker_panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

// SAFETY: `task` is synchronized by `dispatch_lock` + `generation` (Release/Acquire/SeqCst)
// and `remaining` (AcqRel) so no concurrent read/write ever occurs.
unsafe impl Sync for PoolShared {}

/// RAII guard that guarantees all active workers have finished dereferencing the caller's
/// stack closure before `parallel_for` returns or unwinds on panic.
struct PoolWaitGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for PoolWaitGuard<'_> {
    fn drop(&mut self) {
        const CALLER_SPIN_ITERS: usize = 32_768;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            let mut done = false;
            for _ in 0..CALLER_SPIN_ITERS {
                std::hint::spin_loop();
                if self.shared.remaining.load(Ordering::Acquire) == 0 {
                    done = true;
                    break;
                }
            }
            if !done {
                let dg = self
                    .shared
                    .done_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.shared.caller_parked.store(true, Ordering::SeqCst);
                if self.shared.remaining.load(Ordering::SeqCst) != 0 {
                    drop(
                        self.shared
                            .done_cv
                            .wait(dg)
                            .unwrap_or_else(|e| e.into_inner()),
                    );
                }
                self.shared.caller_parked.store(false, Ordering::Release);
            }
        }
    }
}

struct CpuPool {
    num_workers: usize,
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
}

fn noop_task(_: usize) {}

impl CpuPool {
    fn new(max_threads: usize) -> Self {
        let target_workers = max_threads.saturating_sub(1).min(u16::MAX as usize);
        let noop: &(dyn Fn(usize) + Sync) = &noop_task;
        let shared = Arc::new(PoolShared {
            gen_and_active: CachePadded(AtomicU64::new(0)),
            next_task: CachePadded(AtomicUsize::new(0)),
            remaining: CachePadded(AtomicUsize::new(0)),
            parked_workers: CachePadded(AtomicUsize::new(0)),
            caller_parked: CachePadded(AtomicBool::new(false)),
            has_panic: AtomicBool::new(false),
            task: UnsafeCell::new(PoolTask {
                func: noop as *const _,
                num_tasks: 0,
            }),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            worker_panic: Mutex::new(None),
        });

        let mut spawned_workers = 0usize;
        for _ in 0..target_workers {
            let worker_id = spawned_workers;
            let sh = Arc::clone(&shared);
            let res = std::thread::Builder::new()
                .name(format!("gemma4-cpu-{worker_id}"))
                .spawn(move || {
                    const WORKER_SPIN_ITERS: usize = 32_768;
                    let mut seen_gen = 0u64;
                    loop {
                        let mut state = sh.gen_and_active.load(Ordering::Acquire);
                        let (mut cur_gen, mut active_workers) = unpack_gen_active(state);
                        if cur_gen == seen_gen {
                            for _ in 0..WORKER_SPIN_ITERS {
                                std::hint::spin_loop();
                                state = sh.gen_and_active.load(Ordering::Acquire);
                                (cur_gen, active_workers) = unpack_gen_active(state);
                                if cur_gen != seen_gen {
                                    break;
                                }
                            }
                        }
                        if cur_gen == seen_gen {
                            let mut guard = sh.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                            sh.parked_workers.fetch_add(1, Ordering::SeqCst);
                            loop {
                                state = sh.gen_and_active.load(Ordering::SeqCst);
                                (cur_gen, active_workers) = unpack_gen_active(state);
                                if cur_gen != seen_gen {
                                    break;
                                }
                                guard = sh.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            sh.parked_workers.fetch_sub(1, Ordering::Release);
                        }
                        seen_gen = cur_gen;

                        if worker_id < active_workers {
                            // SAFETY: `worker_id < active_workers` for `cur_gen`, so this worker
                            // is counted in `remaining` and the caller cannot overwrite `task`
                            // until `remaining` reaches 0.
                            let task = unsafe { *sh.task.get() };
                            let res =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    loop {
                                        let idx = sh.next_task.fetch_add(1, Ordering::Relaxed);
                                        if idx >= task.num_tasks {
                                            break;
                                        }
                                        // SAFETY: Caller holds `dispatch_lock` and `PoolWaitGuard`
                                        // blocks until `remaining == 0` even on unwind.
                                        unsafe {
                                            (*task.func)(idx);
                                        }
                                    }
                                }));
                            if let Err(payload) = res {
                                let mut slot =
                                    sh.worker_panic.lock().unwrap_or_else(|e| e.into_inner());
                                if slot.is_none() {
                                    *slot = Some(payload);
                                }
                                sh.has_panic.store(true, Ordering::Release);
                            }
                            if sh.remaining.fetch_sub(1, Ordering::SeqCst) == 1
                                && sh.caller_parked.load(Ordering::SeqCst)
                            {
                                let _g = sh.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                                sh.done_cv.notify_one();
                            }
                        }
                    }
                });
            if res.is_ok() {
                spawned_workers += 1;
            }
        }

        Self {
            num_workers: spawned_workers,
            shared,
            dispatch_lock: Mutex::new(()),
        }
    }

    fn parallel_for<F: Fn(usize) + Sync>(&self, num_tasks: usize, threads: usize, f: F) {
        if num_tasks == 0 {
            return;
        }
        let use_threads = threads.min(self.num_workers + 1).min(num_tasks);
        if use_threads <= 1 {
            for idx in 0..num_tasks {
                f(idx);
            }
            return;
        }

        let active_workers = use_threads - 1;
        let _dispatch = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());

        if self.shared.has_panic.swap(false, Ordering::AcqRel) {
            *self
                .shared
                .worker_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }

        // Erase lifetime for the duration of this synchronized call only.
        let trait_obj: &(dyn Fn(usize) + Sync) = &f;
        let func_ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(trait_obj) };

        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared
            .remaining
            .store(active_workers, Ordering::Release);

        // Guard MUST be constructed before publishing the work so any panic on the caller
        // thread still waits for all active workers to finish before `f` is dropped.
        let wait_guard = PoolWaitGuard {
            shared: &self.shared,
        };

        // Publish task snapshot lock-free; only touch wake_lock/wake_cv if any worker parked.
        // SAFETY: Holding `dispatch_lock` and previous generation finished (`remaining == 0`),
        // and inactive workers never read `task`.
        unsafe {
            *self.shared.task.get() = PoolTask {
                func: func_ptr,
                num_tasks,
            };
        }
        let prev_gen = unpack_gen_active(self.shared.gen_and_active.load(Ordering::Relaxed)).0;
        let next_state = pack_gen_active(prev_gen + 1, active_workers);
        self.shared
            .gen_and_active
            .store(next_state, Ordering::SeqCst);
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _g = self
                .shared
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }

        // Caller thread participates as worker 0
        loop {
            let idx = self.shared.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= num_tasks {
                break;
            }
            f(idx);
        }

        // Wait for all active workers to finish before rethrowing any worker panic.
        drop(wait_guard);

        if self.shared.has_panic.swap(false, Ordering::AcqRel) {
            if let Some(payload) = self
                .shared
                .worker_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

fn global_pool() -> &'static CpuPool {
    static POOL: OnceLock<CpuPool> = OnceLock::new();
    POOL.get_or_init(|| CpuPool::new(default_cpu_threads()))
}

/// Run `f(task_idx)` for `0..num_tasks` across up to `threads` persistent worker threads.
#[inline]
pub fn parallel_for<F: Fn(usize) + Sync>(num_tasks: usize, threads: usize, f: F) {
    if num_tasks <= 1 || threads <= 1 {
        for i in 0..num_tasks {
            f(i);
        }
        return;
    }
    global_pool().parallel_for(num_tasks, threads, f);
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

// ============================================================================
// Direct Quantized GEMV / GEMM (AVX2+FMA+F16C + Weight-Reuse Multi-Row Tiling)
// ============================================================================

/// Pre-quantized `Q8_0` representation of input matrix `A[m, k]` for AVX2 integer
/// `vpmaddubsw`/`vpmaddwd` dot products (`Q4_0 × Q8_0` and `Q8_0 × Q8_0`).
#[cfg(target_arch = "x86_64")]
struct QuantizedInputQ8 {
    /// Contiguous signed `i8` blocks (`[-127, 127]`), length `m * k`.
    qs: Vec<i8>,
    /// Per-block `f32` scales (`amax / 127.0`), length `m * nb`.
    ds: Vec<f32>,
    /// For `Q4_0`: per-block 8×`i32` lane offsets `8 * (x[4l] + x[4l+1] + x[4l+2] + x[4l+3])`,
    /// allowing unsigned nibble `vpmaddubsw` without `-8` / `abs` / `sign` in the weight loop.
    bias: Vec<i32>,
    nb: usize,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_0_avx2(
    x: &[f32],
    out_qs: &mut [i8],
    out_ds: &mut [f32],
    mut out_bias: Option<&mut [i32]>,
) {
    use std::arch::x86_64::*;

    let nb = x.len() / 32;
    let x_ptr = x.as_ptr();
    let qs_ptr = out_qs.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0);
    let min_i = _mm256_set1_epi32(-127);
    let max_i = _mm256_set1_epi32(127);
    let eights_u8 = _mm256_set1_epi8(8);
    let ones_16 = _mm256_set1_epi16(1);

    for b in 0..nb {
        let xb = x_ptr.add(b * 32);
        let v0 = _mm256_loadu_ps(xb);
        let v1 = _mm256_loadu_ps(xb.add(8));
        let v2 = _mm256_loadu_ps(xb.add(16));
        let v3 = _mm256_loadu_ps(xb.add(24));

        let m01 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v0),
            _mm256_andnot_ps(sign_mask, v1),
        );
        let m23 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v2),
            _mm256_andnot_ps(sign_mask, v3),
        );
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));

        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *out_ds.get_unchecked_mut(b) = d;

        let vid = _mm256_set1_ps(id);
        let i0 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), min_i),
            max_i,
        );
        let i1 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vid)), min_i),
            max_i,
        );
        let i2 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), min_i),
            max_i,
        );
        let i3 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vid)), min_i),
            max_i,
        );

        let p0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let q = _mm256_permute4x64_epi64(_mm256_packs_epi16(p0, p1), 0xD8);
        _mm256_storeu_si256(qs_ptr.add(b * 32) as *mut __m256i, q);

        if let Some(ref mut bias_buf) = out_bias {
            let b16 = _mm256_maddubs_epi16(eights_u8, q);
            let b32 = _mm256_madd_epi16(b16, ones_16);
            _mm256_storeu_si256(bias_buf.as_mut_ptr().add(b * 8) as *mut __m256i, b32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn quantize_inputs_q8_0(a: &[f32], m: usize, k: usize, need_q4_bias: bool) -> QuantizedInputQ8 {
    let nb = k / 32;
    let mut qs = vec![0i8; m * k];
    let mut ds = vec![0.0f32; m * nb];
    let mut bias = if need_q4_bias {
        vec![0i32; m * nb * 8]
    } else {
        Vec::new()
    };
    for r in 0..m {
        let x_row = &a[r * k..(r + 1) * k];
        let q_row = &mut qs[r * k..(r + 1) * k];
        let d_row = &mut ds[r * nb..(r + 1) * nb];
        let b_row = if need_q4_bias {
            Some(&mut bias[r * nb * 8..(r + 1) * nb * 8])
        } else {
            None
        };
        // SAFETY: Caller only invokes this after verifying AVX2 + FMA.
        unsafe {
            quantize_row_q8_0_avx2(x_row, q_row, d_row, b_row);
        }
    }
    QuantizedInputQ8 { qs, ds, bias, nb }
}

/// Compute `C[m, n] = A[m, k] * B_quant[n, k]^T` directly from GGML quantized weights
/// without materializing the full F32 weight matrix.
pub fn matmul_nt_quantized(
    a: &[f32],
    b_raw: &[u8],
    ggml_type: GgmlType,
    m: usize,
    n: usize,
    k: usize,
    num_threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let row_bytes = ggml_type.row_bytes(k);
    let work = m * n * k;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(n)
    } else {
        1
    };

    // Pre-quantize input activations once into Q8_0 for AVX2+FMA+F16C integer vpmaddubsw GEMV/GEMM.
    #[cfg(target_arch = "x86_64")]
    let q_input: Option<QuantizedInputQ8> = if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && k.is_multiple_of(32)
        && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
    {
        Some(quantize_inputs_q8_0(a, m, k, ggml_type == GgmlType::Q4_0))
    } else {
        None
    };

    // Split output columns `n` into cache-friendly chunks across persistent threads.
    // Crucially, for `m > 1` (prefill & MTP verification), each thread reads each quantized
    // weight row ONCE and reuses it across all `m` input rows in L1 cache!
    let num_chunks = if threads <= 1 {
        1
    } else {
        // Give 4x finer chunks than thread count for dynamic work-stealing load balance
        (threads * 4).min(n.div_ceil(16)).max(threads).min(n)
    };
    let cols_per_chunk = n.div_ceil(num_chunks);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let col_start = chunk_idx * cols_per_chunk;
        if col_start >= n {
            return;
        }
        let col_end = (col_start + cols_per_chunk).min(n);
        let ptr = out_ptr;
        // SAFETY: Different chunks write strictly disjoint `col` indices `[col_start..col_end)`.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if let Some(ref qi) = q_input {
                match ggml_type {
                    GgmlType::Q4_0 => {
                        if m == 1 {
                            matvec_q4_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, col_start, col_end, ptr.0,
                            );
                        } else {
                            matmul_q4_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, m, n, col_start, col_end, ptr.0,
                            );
                        }
                        return;
                    }
                    GgmlType::Q8_0 => {
                        if m == 1 {
                            matvec_q8_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, col_start, col_end, ptr.0,
                            );
                        } else {
                            matmul_q8_0_q8_0_avx2_f16c(
                                qi, b_raw, row_bytes, m, n, col_start, col_end, ptr.0,
                            );
                        }
                        return;
                    }
                    _ => {}
                }
            }
            matmul_nt_quantized_cols(
                a, b_raw, ggml_type, row_bytes, m, n, k, col_start, col_end, ptr.0,
            );
        }
    });

    out
}

/// Fused CPU `act(x * gate^T) * (x * up^T)` for quantized single-token (`m == 1`) MLP decode.
/// Quantizes `x` once and runs gate, up, and GeGLU/SiLU in a single `parallel_for` dispatch,
/// eliminating 1 barrier, 1 quantization, 2 intermediate heap allocations, and single-threaded GeGLU.
#[allow(clippy::too_many_arguments)]
pub fn mlp_gate_up_geglu_quantized(
    x: &[f32],
    gate_raw: &[u8],
    up_raw: &[u8],
    ggml_type: GgmlType,
    inter: usize,
    k: usize,
    is_silu: bool,
    num_threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; inter];
    if inter == 0 || k == 0 {
        return out;
    }
    let row_bytes = ggml_type.row_bytes(k);
    let work = inter * k * 2;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(inter)
    } else {
        1
    };

    #[cfg(target_arch = "x86_64")]
    let q_input: Option<QuantizedInputQ8> = if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && k.is_multiple_of(32)
        && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
    {
        Some(quantize_inputs_q8_0(x, 1, k, ggml_type == GgmlType::Q4_0))
    } else {
        None
    };

    let num_chunks = if threads <= 1 {
        1
    } else {
        (threads * 4)
            .min(inter.div_ceil(16))
            .max(threads)
            .min(inter)
    };
    let cols_per_chunk = inter.div_ceil(num_chunks);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let col_start = chunk_idx * cols_per_chunk;
        if col_start >= inter {
            return;
        }
        let col_end = (col_start + cols_per_chunk).min(inter);
        let chunk_len = col_end - col_start;
        let mut gate_buf = vec![0.0f32; chunk_len];
        let mut up_buf = vec![0.0f32; chunk_len];
        let g_base = &gate_raw[col_start * row_bytes..col_end * row_bytes];
        let u_base = &up_raw[col_start * row_bytes..col_end * row_bytes];
        unsafe {
            let mut handled = false;
            #[cfg(target_arch = "x86_64")]
            if let Some(ref qi) = q_input {
                match ggml_type {
                    GgmlType::Q4_0 => {
                        matvec_q4_0_q8_0_avx2_f16c(
                            qi,
                            g_base,
                            row_bytes,
                            0,
                            chunk_len,
                            gate_buf.as_mut_ptr(),
                        );
                        matvec_q4_0_q8_0_avx2_f16c(
                            qi,
                            u_base,
                            row_bytes,
                            0,
                            chunk_len,
                            up_buf.as_mut_ptr(),
                        );
                        handled = true;
                    }
                    GgmlType::Q8_0 => {
                        matvec_q8_0_q8_0_avx2_f16c(
                            qi,
                            g_base,
                            row_bytes,
                            0,
                            chunk_len,
                            gate_buf.as_mut_ptr(),
                        );
                        matvec_q8_0_q8_0_avx2_f16c(
                            qi,
                            u_base,
                            row_bytes,
                            0,
                            chunk_len,
                            up_buf.as_mut_ptr(),
                        );
                        handled = true;
                    }
                    _ => {}
                }
            }
            if !handled {
                matmul_nt_quantized_cols(
                    x,
                    g_base,
                    ggml_type,
                    row_bytes,
                    1,
                    chunk_len,
                    k,
                    0,
                    chunk_len,
                    gate_buf.as_mut_ptr(),
                );
                matmul_nt_quantized_cols(
                    x,
                    u_base,
                    ggml_type,
                    row_bytes,
                    1,
                    chunk_len,
                    k,
                    0,
                    chunk_len,
                    up_buf.as_mut_ptr(),
                );
            }
            let ptr = out_ptr;
            if is_silu {
                for i in 0..chunk_len {
                    *ptr.0.add(col_start + i) = silu(gate_buf[i]) * up_buf[i];
                }
            } else {
                for i in 0..chunk_len {
                    *ptr.0.add(col_start + i) = gelu_pytorch_tanh(gate_buf[i]) * up_buf[i];
                }
            }
        }
    });

    out
}

/// Fused CPU `argmax(x * W^T)` for single-token greedy `lm_head` decode.
/// Eliminates the 1 MB logits allocation/write and the second pass over 262K vocab entries.
pub fn argmax_matvec_quantized(
    x: &[f32],
    b_raw: &[u8],
    ggml_type: GgmlType,
    n: usize,
    k: usize,
    num_threads: usize,
) -> u32 {
    if n == 0 || k == 0 {
        return 0;
    }
    let row_bytes = ggml_type.row_bytes(k);
    let threads = if n * k >= 32_768 && num_threads > 1 {
        num_threads.min(n)
    } else {
        1
    };

    #[cfg(target_arch = "x86_64")]
    let q_input: Option<QuantizedInputQ8> = if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && k.is_multiple_of(32)
        && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q8_0)
    {
        Some(quantize_inputs_q8_0(x, 1, k, ggml_type == GgmlType::Q4_0))
    } else {
        None
    };

    let num_chunks = if threads <= 1 {
        1
    } else {
        (threads * 4).min(n.div_ceil(256)).max(threads).min(n)
    };
    #[derive(Clone, Copy)]
    struct SyncBestPtr(*mut (f32, u32));
    unsafe impl Send for SyncBestPtr {}
    unsafe impl Sync for SyncBestPtr {}

    let cols_per_chunk = n.div_ceil(num_chunks);
    let mut chunk_best = vec![(f32::NEG_INFINITY, 0u32); num_chunks];
    let best_ptr = SyncBestPtr(chunk_best.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let col_start = chunk_idx * cols_per_chunk;
        if col_start >= n {
            return;
        }
        let col_end = (col_start + cols_per_chunk).min(n);
        let mut local_best_val = f32::NEG_INFINITY;
        let mut local_best_idx = col_start as u32;
        let mut tile_buf = [0.0f32; 256];
        let mut cur = col_start;
        while cur < col_end {
            let tile_len = (col_end - cur).min(256);
            let w_tile = &b_raw[cur * row_bytes..(cur + tile_len) * row_bytes];
            unsafe {
                let mut handled = false;
                #[cfg(target_arch = "x86_64")]
                if let Some(ref qi) = q_input {
                    match ggml_type {
                        GgmlType::Q4_0 => {
                            matvec_q4_0_q8_0_avx2_f16c(
                                qi,
                                w_tile,
                                row_bytes,
                                0,
                                tile_len,
                                tile_buf.as_mut_ptr(),
                            );
                            handled = true;
                        }
                        GgmlType::Q8_0 => {
                            matvec_q8_0_q8_0_avx2_f16c(
                                qi,
                                w_tile,
                                row_bytes,
                                0,
                                tile_len,
                                tile_buf.as_mut_ptr(),
                            );
                            handled = true;
                        }
                        _ => {}
                    }
                }
                if !handled {
                    matmul_nt_quantized_cols(
                        x,
                        w_tile,
                        ggml_type,
                        row_bytes,
                        1,
                        tile_len,
                        k,
                        0,
                        tile_len,
                        tile_buf.as_mut_ptr(),
                    );
                }
            }
            for (i, &v) in tile_buf[..tile_len].iter().enumerate() {
                if v > local_best_val {
                    local_best_val = v;
                    local_best_idx = (cur + i) as u32;
                }
            }
            cur += tile_len;
        }
        let bp = best_ptr;
        // SAFETY: Each `chunk_idx` writes its own disjoint slot in `chunk_best`.
        unsafe {
            *bp.0.add(chunk_idx) = (local_best_val, local_best_idx);
        }
    });

    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0u32;
    for &(v, idx) in &chunk_best {
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_nt_quantized_cols(
    a: &[f32],
    b_raw: &[u8],
    ggml_type: GgmlType,
    row_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_f16c = has_avx2_fma && is_x86_feature_detected!("f16c");

    if m == 1 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2_fma {
            match ggml_type {
                GgmlType::Q4_0 => {
                    matvec_q4_0_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
                    return;
                }
                GgmlType::Q8_0 => {
                    matvec_q8_0_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
                    return;
                }
                GgmlType::BF16 => {
                    matvec_bf16_avx2(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::F16 if has_f16c => {
                    matvec_f16_avx2_f16c(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::Q4K => {
                    #[cfg(target_arch = "x86_64")]
                    if has_f16c {
                        matvec_q4_k_avx2_f16c(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                        return;
                    }
                    matvec_q4_k_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
                    return;
                }
                _ => {}
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match ggml_type {
                GgmlType::Q4_0 => {
                    matvec_q4_0_neon(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::Q8_0 => {
                    matvec_q8_0_neon(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                GgmlType::BF16 => {
                    matvec_bf16_neon(a, b_raw, row_bytes, k, col_start, col_end, out_ptr);
                    return;
                }
                _ => {}
            }
        }

        let mut scratch = if needs_dequant_scratch(ggml_type) {
            vec![0.0f32; k]
        } else {
            Vec::new()
        };
        for col in col_start..col_end {
            let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
            *out_ptr.add(col) = dot_quantized_row_scalar(a, w_row, ggml_type, &mut scratch);
        }
        return;
    }

    // Multi-row (m > 1): dequantize each weight row ONCE into L1 cache, then dot against all `m`
    // input rows via AVX2+FMA! This eliminates re-reading & re-dequantizing weights `m` times.
    let mut w_f32 = vec![0.0f32; k];
    for col in col_start..col_end {
        let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
        dequantize_row(w_row, ggml_type, &mut w_f32);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2_fma {
            let mut r = 0;
            while r + 4 <= m {
                let (s0, s1, s2, s3) = dot4_f32_avx2(
                    a.as_ptr().add(r * k),
                    a.as_ptr().add((r + 1) * k),
                    a.as_ptr().add((r + 2) * k),
                    a.as_ptr().add((r + 3) * k),
                    w_f32.as_ptr(),
                    k,
                );
                *out_ptr.add(r * n + col) = s0;
                *out_ptr.add((r + 1) * n + col) = s1;
                *out_ptr.add((r + 2) * n + col) = s2;
                *out_ptr.add((r + 3) * n + col) = s3;
                r += 4;
            }
            while r < m {
                let a_row = &a[r * k..(r + 1) * k];
                *out_ptr.add(r * n + col) = dot_f32_avx2(a_row, &w_f32);
                r += 1;
            }
            continue;
        }
        for r in 0..m {
            let a_row = &a[r * k..(r + 1) * k];
            *out_ptr.add(r * n + col) = dot_f32(a_row, &w_f32);
        }
    }
}

#[inline]
fn needs_dequant_scratch(ggml_type: GgmlType) -> bool {
    !matches!(
        ggml_type,
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::BF16 | GgmlType::F16
    )
}

#[inline]
fn dot_quantized_row_scalar(
    x: &[f32],
    w_row: &[u8],
    ggml_type: GgmlType,
    scratch: &mut [f32],
) -> f32 {
    match ggml_type {
        GgmlType::Q8_0 => {
            let nb = x.len() / 32;
            let mut total = 0.0f32;
            for b in 0..nb {
                let blk = &w_row[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let xb = &x[b * 32..(b + 1) * 32];
                let mut sum = 0.0f32;
                for i in 0..32 {
                    sum += xb[i] * (qs[i] as i8) as f32;
                }
                total += sum * d;
            }
            total
        }
        GgmlType::Q4_0 => {
            let nb = x.len() / 32;
            let mut total = 0.0f32;
            for b in 0..nb {
                let blk = &w_row[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let xb = &x[b * 32..(b + 1) * 32];
                let mut sum = 0.0f32;
                for i in 0..16 {
                    let v0 = (qs[i] & 0x0F) as i32 - 8;
                    let v1 = (qs[i] >> 4) as i32 - 8;
                    sum += xb[i] * v0 as f32 + xb[i + 16] * v1 as f32;
                }
                total += sum * d;
            }
            total
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for (&xv, &chunk) in x.iter().zip(w_row.as_chunks::<2>().0.iter()) {
                let wv = f32::from_bits((u16::from_le_bytes(chunk) as u32) << 16);
                sum += xv * wv;
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for (&xv, &chunk) in x.iter().zip(w_row.as_chunks::<2>().0.iter()) {
                let wv = f16_to_f32(u16::from_le_bytes(chunk));
                sum += xv * wv;
            }
            sum
        }
        _ => {
            dequantize_row(w_row, ggml_type, scratch);
            dot_f32(x, scratch)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_q4_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let x_qs = qi.qs.as_ptr();
    let x_ds = qi.ds.as_ptr();
    let x_bias = qi.bias.as_ptr();
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    let mut col = col_start;
    while col + 4 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let w2 = b_raw.as_ptr().add((col + 2) * row_bytes);
        let w3 = b_raw.as_ptr().add((col + 3) * row_bytes);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let vbias = _mm256_loadu_si256(x_bias.add(b * 8) as *const __m256i);
            let dx = *x_ds.add(b);

            let blk0 = w0.add(b * 18);
            let blk1 = w1.add(b * 18);
            let blk2 = w2.add(b * 18);
            let blk3 = w3.add(b * 18);

            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]) as u64;
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]) as u64;
            let h2 = u16::from_le_bytes([*blk2, *blk2.add(1)]) as u64;
            let h3 = u16::from_le_bytes([*blk3, *blk3.add(1)]) as u64;
            let packed_h = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
            let vd = _mm_mul_ps(
                _mm_cvtph_ps(_mm_cvtsi64_si128(packed_h as i64)),
                _mm_set1_ps(dx),
            );
            let d0 = _mm256_broadcastss_ps(vd);
            let d1 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0x55));
            let d2 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xAA));
            let d3 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xFF));

            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let qw0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), mask0f);
            let p0 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, vx), ones16),
                vbias,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);

            let q1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);
            let qw1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), mask0f);
            let p1 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw1, vx), ones16),
                vbias,
            );
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(p1), acc1);

            let q2 = _mm_loadu_si128(blk2.add(2) as *const __m128i);
            let qw2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q2, 4), q2), mask0f);
            let p2 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw2, vx), ones16),
                vbias,
            );
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(p2), acc2);

            let q3 = _mm_loadu_si128(blk3.add(2) as *const __m128i);
            let qw3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q3, 4), q3), mask0f);
            let p3 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw3, vx), ones16),
                vbias,
            );
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(p3), acc3);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        *out_ptr.add(col + 2) = hsum256_ps(acc2);
        *out_ptr.add(col + 3) = hsum256_ps(acc3);
        col += 4;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let vbias = _mm256_loadu_si256(x_bias.add(b * 8) as *const __m256i);
            let blk0 = w0.add(b * 18);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h0 as i32)));
            let d0 = _mm256_set1_ps(dw * *x_ds.add(b));
            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let qw0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), mask0f);
            let p0 = _mm256_sub_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(qw0, vx), ones16),
                vbias,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q4_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let k = nb * 32;
    let b_stride = nb * 8;
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut r = 0;
        while r + 4 <= m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xq1 = qi.qs.as_ptr().add((r + 1) * k);
            let xq2 = qi.qs.as_ptr().add((r + 2) * k);
            let xq3 = qi.qs.as_ptr().add((r + 3) * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let xd1 = qi.ds.as_ptr().add((r + 1) * nb);
            let xd2 = qi.ds.as_ptr().add((r + 2) * nb);
            let xd3 = qi.ds.as_ptr().add((r + 3) * nb);
            let xb0 = qi.bias.as_ptr().add(r * b_stride);
            let xb1 = qi.bias.as_ptr().add((r + 1) * b_stride);
            let xb2 = qi.bias.as_ptr().add((r + 2) * b_stride);
            let xb3 = qi.bias.as_ptr().add((r + 3) * b_stride);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = w.add(b * 18);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let qw = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask0f);

                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let vb0 = _mm256_loadu_si256(xb0.add(b * 8) as *const __m256i);
                let p0 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx0), ones16),
                    vb0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );

                let vx1 = _mm256_loadu_si256(xq1.add(b * 32) as *const __m256i);
                let vb1 = _mm256_loadu_si256(xb1.add(b * 8) as *const __m256i);
                let p1 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx1), ones16),
                    vb1,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd1.add(b)),
                    _mm256_cvtepi32_ps(p1),
                    acc1,
                );

                let vx2 = _mm256_loadu_si256(xq2.add(b * 32) as *const __m256i);
                let vb2 = _mm256_loadu_si256(xb2.add(b * 8) as *const __m256i);
                let p2 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx2), ones16),
                    vb2,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd2.add(b)),
                    _mm256_cvtepi32_ps(p2),
                    acc2,
                );

                let vx3 = _mm256_loadu_si256(xq3.add(b * 32) as *const __m256i);
                let vb3 = _mm256_loadu_si256(xb3.add(b * 8) as *const __m256i);
                let p3 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx3), ones16),
                    vb3,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd3.add(b)),
                    _mm256_cvtepi32_ps(p3),
                    acc3,
                );
            }

            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            *out_ptr.add((r + 1) * n + col) = hsum256_ps(acc1);
            *out_ptr.add((r + 2) * n + col) = hsum256_ps(acc2);
            *out_ptr.add((r + 3) * n + col) = hsum256_ps(acc3);
            r += 4;
        }
        while r < m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let xb0 = qi.bias.as_ptr().add(r * b_stride);
            let mut acc0 = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = w.add(b * 18);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let qw = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), mask0f);
                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let vb0 = _mm256_loadu_si256(xb0.add(b * 8) as *const __m256i);
                let p0 = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(qw, vx0), ones16),
                    vb0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );
            }
            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_q8_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let x_qs = qi.qs.as_ptr();
    let x_ds = qi.ds.as_ptr();
    let ones16 = _mm256_set1_epi16(1);

    let mut col = col_start;
    while col + 4 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let w2 = b_raw.as_ptr().add((col + 2) * row_bytes);
        let w3 = b_raw.as_ptr().add((col + 3) * row_bytes);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let dx = *x_ds.add(b);

            let blk0 = w0.add(b * 34);
            let blk1 = w1.add(b * 34);
            let blk2 = w2.add(b * 34);
            let blk3 = w3.add(b * 34);

            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]) as u64;
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]) as u64;
            let h2 = u16::from_le_bytes([*blk2, *blk2.add(1)]) as u64;
            let h3 = u16::from_le_bytes([*blk3, *blk3.add(1)]) as u64;
            let packed_h = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
            let vd = _mm_mul_ps(
                _mm_cvtph_ps(_mm_cvtsi64_si128(packed_h as i64)),
                _mm_set1_ps(dx),
            );
            let d0 = _mm256_broadcastss_ps(vd);
            let d1 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0x55));
            let d2 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xAA));
            let d3 = _mm256_broadcastss_ps(_mm_shuffle_ps(vd, vd, 0xFF));

            let qw0 = _mm256_loadu_si256(blk0.add(2) as *const __m256i);
            let p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(vx, qw0)),
                ones16,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);

            let qw1 = _mm256_loadu_si256(blk1.add(2) as *const __m256i);
            let p1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw1, qw1), _mm256_sign_epi8(vx, qw1)),
                ones16,
            );
            acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(p1), acc1);

            let qw2 = _mm256_loadu_si256(blk2.add(2) as *const __m256i);
            let p2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw2, qw2), _mm256_sign_epi8(vx, qw2)),
                ones16,
            );
            acc2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(p2), acc2);

            let qw3 = _mm256_loadu_si256(blk3.add(2) as *const __m256i);
            let p3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw3, qw3), _mm256_sign_epi8(vx, qw3)),
                ones16,
            );
            acc3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(p3), acc3);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        *out_ptr.add(col + 2) = hsum256_ps(acc2);
        *out_ptr.add(col + 3) = hsum256_ps(acc3);
        col += 4;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let vx = _mm256_loadu_si256(x_qs.add(b * 32) as *const __m256i);
            let blk0 = w0.add(b * 34);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h0 as i32)));
            let d0 = _mm256_set1_ps(dw * *x_ds.add(b));
            let qw0 = _mm256_loadu_si256(blk0.add(2) as *const __m256i);
            let p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(vx, qw0)),
                ones16,
            );
            acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(p0), acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q8_0_q8_0_avx2_f16c(
    qi: &QuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = qi.nb;
    let k = nb * 32;
    let ones16 = _mm256_set1_epi16(1);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut r = 0;
        while r + 4 <= m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xq1 = qi.qs.as_ptr().add((r + 1) * k);
            let xq2 = qi.qs.as_ptr().add((r + 2) * k);
            let xq3 = qi.qs.as_ptr().add((r + 3) * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let xd1 = qi.ds.as_ptr().add((r + 1) * nb);
            let xd2 = qi.ds.as_ptr().add((r + 2) * nb);
            let xd3 = qi.ds.as_ptr().add((r + 3) * nb);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = w.add(b * 34);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let qw = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let ax = _mm256_sign_epi8(qw, qw);

                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let p0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx0, qw)), ones16);
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );

                let vx1 = _mm256_loadu_si256(xq1.add(b * 32) as *const __m256i);
                let p1 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx1, qw)), ones16);
                acc1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd1.add(b)),
                    _mm256_cvtepi32_ps(p1),
                    acc1,
                );

                let vx2 = _mm256_loadu_si256(xq2.add(b * 32) as *const __m256i);
                let p2 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx2, qw)), ones16);
                acc2 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd2.add(b)),
                    _mm256_cvtepi32_ps(p2),
                    acc2,
                );

                let vx3 = _mm256_loadu_si256(xq3.add(b * 32) as *const __m256i);
                let p3 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx3, qw)), ones16);
                acc3 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd3.add(b)),
                    _mm256_cvtepi32_ps(p3),
                    acc3,
                );
            }

            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            *out_ptr.add((r + 1) * n + col) = hsum256_ps(acc1);
            *out_ptr.add((r + 2) * n + col) = hsum256_ps(acc2);
            *out_ptr.add((r + 3) * n + col) = hsum256_ps(acc3);
            r += 4;
        }
        while r < m {
            let xq0 = qi.qs.as_ptr().add(r * k);
            let xd0 = qi.ds.as_ptr().add(r * nb);
            let mut acc0 = _mm256_setzero_ps();
            for b in 0..nb {
                let blk = w.add(b * 34);
                let h = u16::from_le_bytes([*blk, *blk.add(1)]);
                let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
                let qw = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                let ax = _mm256_sign_epi8(qw, qw);
                let vx0 = _mm256_loadu_si256(xq0.add(b * 32) as *const __m256i);
                let p0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(vx0, qw)), ones16);
                acc0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *xd0.add(b)),
                    _mm256_cvtepi32_ps(p0),
                    acc0,
                );
            }
            *out_ptr.add(r * n + col) = hsum256_ps(acc0);
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_q4_k_avx2_f16c(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let nb = k / 256;
    let x_ptr = x.as_ptr();
    let mask0f = _mm_set1_epi8(0x0F);

    for col in col_start..col_end {
        let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = &w_row[b * 144..(b + 1) * 144];
            let hd = u16::from_le_bytes([blk[0], blk[1]]) as u32;
            let hdm = u16::from_le_bytes([blk[2], blk[3]]) as u32;
            let vdd = _mm_cvtph_ps(_mm_cvtsi32_si128((hd | (hdm << 16)) as i32));
            let d = _mm_cvtss_f32(vdd);
            let dmin = _mm_cvtss_f32(_mm_shuffle_ps(vdd, vdd, 0x55));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xb_base = x_ptr.add(b * 256);

            let mut is = 0usize;
            let mut q_off = 0usize;
            for j in (0..256).step_by(64) {
                let (sc1, m1) = get_scale_min_k4_cpu(is, scales);
                let (sc2, m2) = get_scale_min_k4_cpu(is + 1, scales);
                let d1 = _mm256_set1_ps(d * sc1 as f32);
                let min1 = _mm256_set1_ps(-(dmin * m1 as f32));
                let d2 = _mm256_set1_ps(d * sc2 as f32);
                let min2 = _mm256_set1_ps(-(dmin * m2 as f32));

                let qa = _mm_loadu_si128(qs_ptr.add(q_off) as *const __m128i);
                let qb = _mm_loadu_si128(qs_ptr.add(q_off + 16) as *const __m128i);

                let lo_a = _mm_and_si128(qa, mask0f);
                let lo_b = _mm_and_si128(qb, mask0f);
                let hi_a = _mm_and_si128(_mm_srli_epi16(qa, 4), mask0f);
                let hi_b = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);

                let x_lo = xb_base.add(j);
                let x_hi = xb_base.add(j + 32);

                let vx_l0 = _mm256_loadu_ps(x_lo);
                let vx_l1 = _mm256_loadu_ps(x_lo.add(8));
                let vx_l2 = _mm256_loadu_ps(x_lo.add(16));
                let vx_l3 = _mm256_loadu_ps(x_lo.add(24));

                let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_a)), vx_l0);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_a, 8))),
                    vx_l1,
                    s1,
                );
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b)), vx_l2, s1);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_b, 8))),
                    vx_l3,
                    s1,
                );
                let xsum1 = _mm256_add_ps(_mm256_add_ps(vx_l0, vx_l1), _mm256_add_ps(vx_l2, vx_l3));
                acc = _mm256_fmadd_ps(s1, d1, acc);
                acc = _mm256_fmadd_ps(xsum1, min1, acc);

                let vx_h0 = _mm256_loadu_ps(x_hi);
                let vx_h1 = _mm256_loadu_ps(x_hi.add(8));
                let vx_h2 = _mm256_loadu_ps(x_hi.add(16));
                let vx_h3 = _mm256_loadu_ps(x_hi.add(24));

                let mut s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_a)), vx_h0);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_a, 8))),
                    vx_h1,
                    s2,
                );
                s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b)), vx_h2, s2);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_b, 8))),
                    vx_h3,
                    s2,
                );
                let xsum2 = _mm256_add_ps(_mm256_add_ps(vx_h0, vx_h1), _mm256_add_ps(vx_h2, vx_h3));
                acc = _mm256_fmadd_ps(s2, d2, acc);
                acc = _mm256_fmadd_ps(xsum2, min2, acc);

                q_off += 32;
                is += 2;
            }
        }
        *out_ptr.add(col) = hsum256_ps(acc);
    }
}

// ============================================================================
// AVX2 + FMA (+ F16C) Quantized GEMV Kernels (fallback when F16C unavailable)
// ============================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_bits_to_f32_hw(h: u16) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let v = _mm_cvtsi32_si128(h as i32);
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q4_0_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = k / 32;
    let x_ptr = x.as_ptr();
    let mask0f = _mm_set1_epi8(0x0F);
    let sub8 = _mm_set1_epi8(8);

    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let vx0 = _mm256_loadu_ps(xb);
            let vx1 = _mm256_loadu_ps(xb.add(8));
            let vx2 = _mm256_loadu_ps(xb.add(16));
            let vx3 = _mm256_loadu_ps(xb.add(24));

            // Row 0
            let blk0 = w0.add(b * 18);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let lo0 = _mm_sub_epi8(_mm_and_si128(q0, mask0f), sub8);
            let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f), sub8);
            let mut s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), vx0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
                vx1,
                s0,
            );
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), vx2, s0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
                vx3,
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);

            // Row 1 (reuses vx0..vx3 in registers)
            let blk1 = w1.add(b * 18);
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]);
            let d1 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h1)
            } else {
                f16_to_f32(h1)
            });
            let q1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);
            let lo1 = _mm_sub_epi8(_mm_and_si128(q1, mask0f), sub8);
            let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), mask0f), sub8);
            let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), vx0);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))),
                vx1,
                s1,
            );
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), vx2, s1);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))),
                vx3,
                s1,
            );
            acc1 = _mm256_fmadd_ps(s1, d1, acc1);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        col += 2;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let blk0 = w0.add(b * 18);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let lo0 = _mm_sub_epi8(_mm_and_si128(q0, mask0f), sub8);
            let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f), sub8);
            let mut s0 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),
                _mm256_loadu_ps(xb),
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
                _mm256_loadu_ps(xb.add(8)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),
                _mm256_loadu_ps(xb.add(16)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
                _mm256_loadu_ps(xb.add(24)),
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q8_0_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = k / 32;
    let x_ptr = x.as_ptr();

    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let vx0 = _mm256_loadu_ps(xb);
            let vx1 = _mm256_loadu_ps(xb.add(8));
            let vx2 = _mm256_loadu_ps(xb.add(16));
            let vx3 = _mm256_loadu_ps(xb.add(24));

            // Row 0
            let blk0 = w0.add(b * 34);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0a = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let q0b = _mm_loadu_si128(blk0.add(18) as *const __m128i);
            let mut s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)), vx0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a, 8))),
                vx1,
                s0,
            );
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)), vx2, s0);
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b, 8))),
                vx3,
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);

            // Row 1
            let blk1 = w1.add(b * 34);
            let h1 = u16::from_le_bytes([*blk1, *blk1.add(1)]);
            let d1 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h1)
            } else {
                f16_to_f32(h1)
            });
            let q1a = _mm_loadu_si128(blk1.add(2) as *const __m128i);
            let q1b = _mm_loadu_si128(blk1.add(18) as *const __m128i);
            let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1a)), vx0);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1a, 8))),
                vx1,
                s1,
            );
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1b)), vx2, s1);
            s1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1b, 8))),
                vx3,
                s1,
            );
            acc1 = _mm256_fmadd_ps(s1, d1, acc1);
        }

        *out_ptr.add(col) = hsum256_ps(acc0);
        *out_ptr.add(col + 1) = hsum256_ps(acc1);
        col += 2;
    }

    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        for b in 0..nb {
            let xb = x_ptr.add(b * 32);
            let blk0 = w0.add(b * 34);
            let h0 = u16::from_le_bytes([*blk0, *blk0.add(1)]);
            let d0 = _mm256_set1_ps(if use_f16c {
                f16_bits_to_f32_hw(h0)
            } else {
                f16_to_f32(h0)
            });
            let q0a = _mm_loadu_si128(blk0.add(2) as *const __m128i);
            let q0b = _mm_loadu_si128(blk0.add(18) as *const __m128i);
            let mut s0 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0a)),
                _mm256_loadu_ps(xb),
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0a, 8))),
                _mm256_loadu_ps(xb.add(8)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0b)),
                _mm256_loadu_ps(xb.add(16)),
                s0,
            );
            s0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0b, 8))),
                _mm256_loadu_ps(xb.add(24)),
                s0,
            );
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);
        }
        *out_ptr.add(col) = hsum256_ps(acc0);
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_bf16_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    let k8 = k & !7;
    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let b0 = _mm_loadu_si128(w0.add(i * 2) as *const __m128i);
            let b1 = _mm_loadu_si128(w1.add(i * 2) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            acc1 = _mm256_fmadd_ps(vx, f1, acc1);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        while i < k {
            let xv = *x_ptr.add(i);
            let v0 = f32::from_bits(
                (u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]) as u32) << 16,
            );
            let v1 = f32::from_bits(
                (u16::from_le_bytes([*w1.add(i * 2), *w1.add(i * 2 + 1)]) as u32) << 16,
            );
            s0 += xv * v0;
            s1 += xv * v1;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        *out_ptr.add(col + 1) = s1;
        col += 2;
    }
    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let b0 = _mm_loadu_si128(w0.add(i * 2) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        while i < k {
            let v0 = f32::from_bits(
                (u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]) as u32) << 16,
            );
            s0 += *x_ptr.add(i) * v0;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_f16_avx2_f16c(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x_ptr = x.as_ptr();
    let k8 = k & !7;
    let mut col = col_start;
    while col + 2 <= col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let w1 = b_raw.as_ptr().add((col + 1) * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i * 2) as *const __m128i));
            let f1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(i * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            acc1 = _mm256_fmadd_ps(vx, f1, acc1);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        while i < k {
            let xv = *x_ptr.add(i);
            let v0 = f16_to_f32(u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]));
            let v1 = f16_to_f32(u16::from_le_bytes([*w1.add(i * 2), *w1.add(i * 2 + 1)]));
            s0 += xv * v0;
            s1 += xv * v1;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        *out_ptr.add(col + 1) = s1;
        col += 2;
    }
    while col < col_end {
        let w0 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(vx, f0, acc0);
            i += 8;
        }
        let mut s0 = hsum256_ps(acc0);
        while i < k {
            let v0 = f16_to_f32(u16::from_le_bytes([*w0.add(i * 2), *w0.add(i * 2 + 1)]));
            s0 += *x_ptr.add(i) * v0;
            i += 1;
        }
        *out_ptr.add(col) = s0;
        col += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn get_scale_min_k4_cpu(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q4_k_avx2(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = k / 256;
    let x_ptr = x.as_ptr();
    let mask0f = _mm_set1_epi8(0x0F);

    for col in col_start..col_end {
        let w_row = &b_raw[col * row_bytes..(col + 1) * row_bytes];
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let blk = &w_row[b * 144..(b + 1) * 144];
            let hd = u16::from_le_bytes([blk[0], blk[1]]);
            let hdm = u16::from_le_bytes([blk[2], blk[3]]);
            let d = if use_f16c {
                f16_bits_to_f32_hw(hd)
            } else {
                f16_to_f32(hd)
            };
            let dmin = if use_f16c {
                f16_bits_to_f32_hw(hdm)
            } else {
                f16_to_f32(hdm)
            };
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xb_base = x_ptr.add(b * 256);

            let mut is = 0usize;
            let mut q_off = 0usize;
            for j in (0..256).step_by(64) {
                let (sc1, m1) = get_scale_min_k4_cpu(is, scales);
                let (sc2, m2) = get_scale_min_k4_cpu(is + 1, scales);
                let d1 = _mm256_set1_ps(d * sc1 as f32);
                let min1 = _mm256_set1_ps(-(dmin * m1 as f32));
                let d2 = _mm256_set1_ps(d * sc2 as f32);
                let min2 = _mm256_set1_ps(-(dmin * m2 as f32));

                let qa = _mm_loadu_si128(qs_ptr.add(q_off) as *const __m128i);
                let qb = _mm_loadu_si128(qs_ptr.add(q_off + 16) as *const __m128i);

                let lo_a = _mm_and_si128(qa, mask0f);
                let lo_b = _mm_and_si128(qb, mask0f);
                let hi_a = _mm_and_si128(_mm_srli_epi16(qa, 4), mask0f);
                let hi_b = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);

                let x_lo = xb_base.add(j);
                let x_hi = xb_base.add(j + 32);

                let vx_l0 = _mm256_loadu_ps(x_lo);
                let vx_l1 = _mm256_loadu_ps(x_lo.add(8));
                let vx_l2 = _mm256_loadu_ps(x_lo.add(16));
                let vx_l3 = _mm256_loadu_ps(x_lo.add(24));

                let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_a)), vx_l0);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_a, 8))),
                    vx_l1,
                    s1,
                );
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b)), vx_l2, s1);
                s1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_b, 8))),
                    vx_l3,
                    s1,
                );
                let xsum1 = _mm256_add_ps(_mm256_add_ps(vx_l0, vx_l1), _mm256_add_ps(vx_l2, vx_l3));
                acc = _mm256_fmadd_ps(s1, d1, acc);
                acc = _mm256_fmadd_ps(xsum1, min1, acc);

                let vx_h0 = _mm256_loadu_ps(x_hi);
                let vx_h1 = _mm256_loadu_ps(x_hi.add(8));
                let vx_h2 = _mm256_loadu_ps(x_hi.add(16));
                let vx_h3 = _mm256_loadu_ps(x_hi.add(24));

                let mut s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_a)), vx_h0);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_a, 8))),
                    vx_h1,
                    s2,
                );
                s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b)), vx_h2, s2);
                s2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_b, 8))),
                    vx_h3,
                    s2,
                );
                let xsum2 = _mm256_add_ps(_mm256_add_ps(vx_h0, vx_h1), _mm256_add_ps(vx_h2, vx_h3));
                acc = _mm256_fmadd_ps(s2, d2, acc);
                acc = _mm256_fmadd_ps(xsum2, min2, acc);

                q_off += 32;
                is += 2;
            }
        }
        *out_ptr.add(col) = hsum256_ps(acc);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_avx2(
    a0: *const f32,
    a1: *const f32,
    a2: *const f32,
    a3: *const f32,
    w: *const f32,
    k: usize,
) -> (f32, f32, f32, f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let k8 = k & !7;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;
    while i < k8 {
        let vw = _mm256_loadu_ps(w.add(i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0.add(i)), vw, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1.add(i)), vw, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2.add(i)), vw, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3.add(i)), vw, acc3);
        i += 8;
    }
    let mut s0 = hsum256_ps(acc0);
    let mut s1 = hsum256_ps(acc1);
    let mut s2 = hsum256_ps(acc2);
    let mut s3 = hsum256_ps(acc3);
    while i < k {
        let wv = *w.add(i);
        s0 += *a0.add(i) * wv;
        s1 += *a1.add(i) * wv;
        s2 += *a2.add(i) * wv;
        s3 += *a3.add(i) * wv;
        i += 1;
    }
    (s0, s1, s2, s3)
}

// ============================================================================
// F32 GEMV / GEMM (AVX2+FMA + Persistent ThreadPool)
// ============================================================================

/// Compute `C[m, n] = A[m, k] * B[n, k]^T` (row-major).
pub fn matmul_nt(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    num_threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let work = m * n * k;
    let threads = if work >= 32_768 && num_threads > 1 {
        num_threads.min(if m >= 4 { m } else { n })
    } else {
        1
    };

    if threads <= 1 {
        matmul_nt_range(a, b, &mut out, m, n, k, 0, n);
        return out;
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    if m >= threads {
        let num_chunks = (threads * 2).min(m);
        let rows_per_chunk = m.div_ceil(num_chunks);
        parallel_for(num_chunks, threads, |chunk_idx| {
            let row_start = chunk_idx * rows_per_chunk;
            if row_start >= m {
                return;
            }
            let take = rows_per_chunk.min(m - row_start);
            let a_chunk = &a[row_start * k..(row_start + take) * k];
            let ptr = out_ptr;
            // SAFETY: Disjoint row ranges in `out`.
            let out_chunk =
                unsafe { std::slice::from_raw_parts_mut(ptr.0.add(row_start * n), take * n) };
            matmul_nt_range(a_chunk, b, out_chunk, take, n, k, 0, n);
        });
    } else if m == 1 {
        let num_chunks = (threads * 4).min(n.div_ceil(16)).max(threads).min(n);
        let cols_per_chunk = n.div_ceil(num_chunks);
        parallel_for(num_chunks, threads, |chunk_idx| {
            let col_start = chunk_idx * cols_per_chunk;
            if col_start >= n {
                return;
            }
            let take = cols_per_chunk.min(n - col_start);
            let b_chunk = &b[col_start * k..(col_start + take) * k];
            let ptr = out_ptr;
            // SAFETY: Disjoint column ranges in `out`.
            let out_chunk = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(col_start), take) };
            matvec_nt(a, b_chunk, out_chunk, take, k);
        });
    } else {
        // Small m > 1 (e.g. MTP verification m=5): parallelize over columns N so all threads stay busy
        let num_chunks = (threads * 4).min(n.div_ceil(16)).max(threads).min(n);
        let cols_per_chunk = n.div_ceil(num_chunks);
        parallel_for(num_chunks, threads, |chunk_idx| {
            let col_start = chunk_idx * cols_per_chunk;
            if col_start >= n {
                return;
            }
            let col_end = (col_start + cols_per_chunk).min(n);
            let ptr = out_ptr;
            // SAFETY: Disjoint column ranges `[col_start..col_end)` per chunk.
            unsafe {
                for r in 0..m {
                    let a_row = &a[r * k..(r + 1) * k];
                    let out_slice = std::slice::from_raw_parts_mut(
                        ptr.0.add(r * n + col_start),
                        col_end - col_start,
                    );
                    let b_slice = &b[col_start * k..col_end * k];
                    matvec_nt(a_row, b_slice, out_slice, col_end - col_start, k);
                }
            }
        });
    }

    out
}

fn matvec_nt(x: &[f32], w: &[f32], out: &mut [f32], n: usize, k: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA were just verified via runtime detection.
        unsafe {
            matvec_nt_avx2(x, w, out, n, k);
        }
        return;
    }

    for row in 0..n {
        let w_row = &w[row * k..(row + 1) * k];
        let mut sum = 0.0f32;
        for i in 0..k {
            sum += x[i] * w_row[i];
        }
        out[row] = sum;
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_nt_range(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let out_row = &mut out[r * n + col_start..r * n + col_end];
        let b_slice = &b[col_start * k..col_end * k];
        matvec_nt(a_row, b_slice, out_row, col_end - col_start, k);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_nt_avx2(x: &[f32], w: &[f32], out: &mut [f32], n: usize, k: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut row = 0;
    let x_ptr = x.as_ptr();
    let k8 = k & !7;

    // 4-row unrolled GEMV: loads x[i..i+8] once and reuses across 4 output rows.
    while row + 4 <= n {
        let w0 = w.as_ptr().add(row * k);
        let w1 = w.as_ptr().add((row + 1) * k);
        let w2 = w.as_ptr().add((row + 2) * k);
        let w3 = w.as_ptr().add((row + 3) * k);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1.add(i)), acc1);
            acc2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2.add(i)), acc2);
            acc3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3.add(i)), acc3);
            i += 8;
        }

        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        let mut s2 = hsum256_ps(acc2);
        let mut s3 = hsum256_ps(acc3);

        while i < k {
            let xv = *x_ptr.add(i);
            s0 += xv * *w0.add(i);
            s1 += xv * *w1.add(i);
            s2 += xv * *w2.add(i);
            s3 += xv * *w3.add(i);
            i += 1;
        }

        out[row] = s0;
        out[row + 1] = s1;
        out[row + 2] = s2;
        out[row + 3] = s3;
        row += 4;
    }

    while row < n {
        let w0 = w.as_ptr().add(row * k);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < k8 {
            let vx = _mm256_loadu_ps(x_ptr.add(i));
            acc = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(i)), acc);
            i += 8;
        }
        let mut s = hsum256_ps(acc);
        while i < k {
            s += *x_ptr.add(i) * *w0.add(i);
            i += 1;
        }
        out[row] = s;
        row += 1;
    }
}

#[cfg(target_arch = "x86")]
use std::arch::x86::__m256 as ArchM256;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::__m256 as ArchM256;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: ArchM256) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Fast SIMD dot product for attention score computation.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA checked.
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets (Apple Silicon, ARM64 Linux).
        return unsafe { dot_f32_neon(a, b) };
    }
    #[allow(unreachable_code)]
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        i += 8;
    }
    acc0 = vaddq_f32(acc0, acc1);
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut s = vaddvq_f32(acc0);
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "aarch64")]
unsafe fn axpy_f32_neon(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 4 <= n {
        let vd = vld1q_f32(dp.add(i));
        let vr = vfmaq_f32(vd, vs, vld1q_f32(sp.add(i)));
        vst1q_f32(dp.add(i), vr);
        i += 4;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_dot_i8x16_f32(
    q: std::arch::aarch64::int8x16_t,
    xp: *const f32,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let lo16 = vmovl_s8(vget_low_s8(q));
    let hi16 = vmovl_s8(vget_high_s8(q));
    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
    let a0 = vmulq_f32(f0, vld1q_f32(xp));
    let a1 = vfmaq_f32(a0, f1, vld1q_f32(xp.add(4)));
    let a2 = vfmaq_f32(a1, f2, vld1q_f32(xp.add(8)));
    vfmaq_f32(a2, f3, vld1q_f32(xp.add(12)))
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q4_0_neon(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb = k / 32;
    let x_ptr = x.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let blk = w.add(b * 18);
            let h = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = vdupq_n_f32(f16_to_f32(h));
            let qs = vld1q_u8(blk.add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask0f)), sub8);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
            let xb = x_ptr.add(b * 32);
            let bsum = vaddq_f32(
                neon_dot_i8x16_f32(lo, xb),
                neon_dot_i8x16_f32(hi, xb.add(16)),
            );
            acc = vfmaq_f32(acc, bsum, d);
        }
        *out_ptr.add(col) = vaddvq_f32(acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_q8_0_neon(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb = k / 32;
    let x_ptr = x.as_ptr();

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let blk = w.add(b * 34);
            let h = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = vdupq_n_f32(f16_to_f32(h));
            let q0 = vld1q_s8(blk.add(2) as *const i8);
            let q1 = vld1q_s8(blk.add(18) as *const i8);
            let xb = x_ptr.add(b * 32);
            let bsum = vaddq_f32(
                neon_dot_i8x16_f32(q0, xb),
                neon_dot_i8x16_f32(q1, xb.add(16)),
            );
            acc = vfmaq_f32(acc, bsum, d);
        }
        *out_ptr.add(col) = vaddvq_f32(acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_bf16_neon(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let x_ptr = x.as_ptr();
    let k8 = k & !7;
    for col in col_start..col_end {
        let w_u8 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < k8 {
            let u0 = vreinterpret_u16_u8(vld1_u8(w_u8.add(i * 2)));
            let u1 = vreinterpret_u16_u8(vld1_u8(w_u8.add((i + 4) * 2)));
            let f0 = vreinterpretq_f32_u32(vshll_n_u16(u0, 16));
            let f1 = vreinterpretq_f32_u32(vshll_n_u16(u1, 16));
            acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x_ptr.add(i)));
            acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x_ptr.add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < k {
            let bits = u16::from_le_bytes([*w_u8.add(i * 2), *w_u8.add(i * 2 + 1)]);
            s += f32::from_bits((bits as u32) << 16) * *x_ptr.add(i);
            i += 1;
        }
        *out_ptr.add(col) = s;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let n = a.len();
    let n8 = n & !7;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < n8 {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc);
        i += 8;
    }
    let mut s = hsum256_ps(acc);
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

/// Fast SIMD `dst[i] += scale * src[i]` (used in attention value accumulation).
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA checked.
        unsafe {
            axpy_f32_avx2(dst, src, scale);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        unsafe {
            axpy_f32_neon(dst, src, scale);
        }
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let n = dst.len();
    let n8 = n & !7;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    while i < n8 {
        let vd = _mm256_loadu_ps(dp.add(i));
        let vr = _mm256_fmadd_ps(vs, _mm256_loadu_ps(sp.add(i)), vd);
        _mm256_storeu_ps(dp.add(i), vr);
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

/// Exact Gemma4RMSNorm: `x * pow(mean(x^2) + eps, -0.5) * weight` (weight is plain `w`, NOT `1 + w`!).
pub fn rmsnorm(x: &[f32], weight: Option<&[f32]>, rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let sum_sq = dot_f32(row, row);
        let inv_rms = (sum_sq / dim as f32 + eps).powf(-0.5);
        if let Some(w) = weight {
            for i in 0..dim {
                dst[i] = row[i] * inv_rms * w[i];
            }
        } else {
            for i in 0..dim {
                dst[i] = row[i] * inv_rms;
            }
        }
    }
    out
}

/// LayerNorm without bias (used in Gemma 4 Audio SubSampleConvProjectionLayer).
pub fn layernorm_no_bias(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv_std = (var + eps).powf(-0.5);
        for i in 0..dim {
            dst[i] = (row[i] - mean) * inv_std * weight[i];
        }
    }
    out
}

#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn geglu(gate: &[f32], up: &[f32], is_silu: bool) -> Vec<f32> {
    if is_silu {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect()
    } else {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| gelu_pytorch_tanh(g) * u)
            .collect()
    }
}

pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// Multi-threaded causal / sliding-window / vision-bidirectional GQA attention (`scaling = 1.0`).
///
/// For single-token decode (`seq_len == 1 && vision_block_ids.is_none()`), uses tiled
/// Split-KV FlashDecoding grouped by KV head: each K/V vector is loaded once for all
/// `kv_groups` query heads sharing that KV head (cutting RAM bandwidth by `kv_groups`x)
/// and long KV histories are split across all available CPU threads.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    past_len: usize,
    total_kv: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    vision_block_ids: Option<&[i32]>,
    kv_ring_cap: usize,
    num_threads: usize,
) -> Vec<f32> {
    let kv_groups = num_heads / num_kv_heads;
    let mut attn_out = vec![0.0f32; seq_len * num_heads * head_dim];
    let use_vision_bidir = vision_block_ids.is_some();

    // Fast path: single-token causal/sliding decode with Split-KV + GQA KV-head grouping.
    if seq_len == 1 && !use_vision_bidir {
        let q_pos = past_len;
        let ki_end = (q_pos + 1).min(total_kv);
        let ki_start = match sliding_window {
            Some(w) if q_pos + 1 > w => q_pos + 1 - w,
            _ => 0,
        };
        let kv_len = ki_end.saturating_sub(ki_start);
        if kv_len == 0 {
            return attn_out;
        }

        const TILE: usize = 64;
        let max_splits = (kv_len / 64).clamp(1, 32);
        let num_splits = if num_threads > 1 && kv_len >= 128 {
            num_threads.div_ceil(num_kv_heads).min(max_splits).max(1)
        } else {
            1
        };

        let total_tasks = num_kv_heads * num_splits;
        let threads = if kv_len * num_heads * head_dim >= 32_768 && num_threads > 1 {
            num_threads.min(total_tasks)
        } else {
            1
        };

        // Per-(split, head) partial accumulators: m, l, and O[head_dim].
        let mut split_m = vec![f32::NEG_INFINITY; num_splits * num_heads];
        let mut split_l = vec![0.0f32; num_splits * num_heads];
        let mut split_o = vec![0.0f32; num_splits * num_heads * head_dim];

        let m_ptr = SyncMutPtr(split_m.as_mut_ptr());
        let l_ptr = SyncMutPtr(split_l.as_mut_ptr());
        let o_ptr = SyncMutPtr(split_o.as_mut_ptr());

        let chunk = kv_len.div_ceil(num_splits);
        parallel_for(total_tasks, threads, |task| {
            let kvh = task / num_splits;
            let sp = task % num_splits;
            let s_start = ki_start + sp * chunk;
            let s_end = (s_start + chunk).min(ki_end);
            if s_start >= s_end {
                return;
            }
            let h_base = kvh * kv_groups;

            let mut m_acc = vec![f32::NEG_INFINITY; kv_groups];
            let mut l_acc = vec![0.0f32; kv_groups];
            let mut o_acc = vec![0.0f32; kv_groups * head_dim];
            let mut tile_scores = vec![0.0f32; kv_groups * TILE];

            let mut t0 = s_start;
            while t0 < s_end {
                let tlen = (s_end - t0).min(TILE);

                // 1. Load each K vector once and dot with all `kv_groups` Q heads.
                for ti in 0..tlen {
                    let ki = t0 + ti;
                    let slot = if kv_ring_cap > 0 {
                        ki % kv_ring_cap
                    } else {
                        ki
                    };
                    let k_off = (slot * num_kv_heads + kvh) * head_dim;
                    let k_vec = &k_cache[k_off..k_off + head_dim];
                    for g in 0..kv_groups {
                        let h = h_base + g;
                        let q_vec = &q[h * head_dim..(h + 1) * head_dim];
                        tile_scores[g * TILE + ti] = dot_f32(q_vec, k_vec);
                    }
                }

                // 2. Online softmax update once per tile (not per token).
                for g in 0..kv_groups {
                    let sc = &mut tile_scores[g * TILE..g * TILE + tlen];
                    let mut tmax = f32::NEG_INFINITY;
                    for &s in sc.iter() {
                        if s > tmax {
                            tmax = s;
                        }
                    }
                    let new_m = m_acc[g].max(tmax);
                    let exp_old = if l_acc[g] > 0.0 {
                        (m_acc[g] - new_m).exp()
                    } else {
                        0.0
                    };
                    if exp_old != 1.0 && l_acc[g] > 0.0 {
                        let o_slice = &mut o_acc[g * head_dim..(g + 1) * head_dim];
                        for x in o_slice.iter_mut() {
                            *x *= exp_old;
                        }
                    }
                    let mut tile_l = 0.0f32;
                    for s in sc.iter_mut() {
                        let w = (*s - new_m).exp();
                        *s = w;
                        tile_l += w;
                    }
                    l_acc[g] = l_acc[g] * exp_old + tile_l;
                    m_acc[g] = new_m;
                }

                // 3. Load each V vector once and accumulate across all `kv_groups` Q heads.
                for ti in 0..tlen {
                    let ki = t0 + ti;
                    let slot = if kv_ring_cap > 0 {
                        ki % kv_ring_cap
                    } else {
                        ki
                    };
                    let v_off = (slot * num_kv_heads + kvh) * head_dim;
                    let v_vec = &v_cache[v_off..v_off + head_dim];
                    for g in 0..kv_groups {
                        let w = tile_scores[g * TILE + ti];
                        if w != 0.0 {
                            axpy_f32(&mut o_acc[g * head_dim..(g + 1) * head_dim], v_vec, w);
                        }
                    }
                }

                t0 += tlen;
            }

            // SAFETY: Each `(sp, h_base + g)` is owned exclusively by this `(kvh, sp)` task.
            let mp = m_ptr;
            let lp = l_ptr;
            let op = o_ptr;
            for g in 0..kv_groups {
                let h = h_base + g;
                let idx = sp * num_heads + h;
                unsafe {
                    *mp.0.add(idx) = m_acc[g];
                    *lp.0.add(idx) = l_acc[g];
                    std::ptr::copy_nonoverlapping(
                        o_acc.as_ptr().add(g * head_dim),
                        op.0.add(idx * head_dim),
                        head_dim,
                    );
                }
            }
        });

        // Combine splits per head via exact log-sum-exp.
        for h in 0..num_heads {
            let mut g_m = f32::NEG_INFINITY;
            for sp in 0..num_splits {
                let idx = sp * num_heads + h;
                if split_l[idx] > 0.0 && split_m[idx] > g_m {
                    g_m = split_m[idx];
                }
            }
            let o_dst = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            let mut g_l = 0.0f32;
            for sp in 0..num_splits {
                let idx = sp * num_heads + h;
                let sl = split_l[idx];
                if sl > 0.0 {
                    let alpha = (split_m[idx] - g_m).exp();
                    g_l += sl * alpha;
                    let o_src = &split_o[idx * head_dim..(idx + 1) * head_dim];
                    axpy_f32(o_dst, o_src, alpha);
                }
            }
            if g_l > 0.0 {
                let inv_l = 1.0 / g_l;
                for x in o_dst.iter_mut() {
                    *x *= inv_l;
                }
            }
        }
        return attn_out;
    }

    let work = seq_len * total_kv * num_heads * head_dim;
    let threads = if work >= 65_536 && num_threads > 1 {
        num_threads.min(num_heads)
    } else {
        1
    };
    let out_ptr = SyncMutPtr(attn_out.as_mut_ptr());

    parallel_for(num_heads, threads, |h| {
        let kvh = h / kv_groups;
        let mut scores = vec![0.0f32; total_kv];
        let ptr = out_ptr;
        for qi in 0..seq_len {
            let q_pos = past_len + qi;
            let q_vec = &q[(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];

            let (ki_start, ki_end) = if use_vision_bidir {
                (0usize, total_kv)
            } else {
                let end = (q_pos + 1).min(total_kv);
                let start = match sliding_window {
                    Some(w) if q_pos + 1 > w => q_pos + 1 - w,
                    _ => 0,
                };
                (start, end)
            };

            if use_vision_bidir {
                let bids = vision_block_ids.unwrap();
                for ki in 0..total_kv {
                    let causal = ki <= q_pos;
                    let same_block =
                        bids[qi] >= 0 && ki >= past_len && bids[qi] == bids[ki - past_len];
                    let in_win = match sliding_window {
                        Some(w) => q_pos.abs_diff(ki) < w,
                        None => true,
                    };
                    if (causal || same_block) && in_win {
                        let slot = if kv_ring_cap > 0 {
                            ki % kv_ring_cap
                        } else {
                            ki
                        };
                        let k_vec = &k_cache[(slot * num_kv_heads + kvh) * head_dim
                            ..(slot * num_kv_heads + kvh + 1) * head_dim];
                        scores[ki] = dot_f32(q_vec, k_vec);
                    } else {
                        scores[ki] = f32::NEG_INFINITY;
                    }
                }
                softmax_inplace(&mut scores);
            } else {
                for (ki, score) in scores.iter_mut().enumerate().take(ki_end).skip(ki_start) {
                    let slot = if kv_ring_cap > 0 {
                        ki % kv_ring_cap
                    } else {
                        ki
                    };
                    let k_vec = &k_cache[(slot * num_kv_heads + kvh) * head_dim
                        ..(slot * num_kv_heads + kvh + 1) * head_dim];
                    *score = dot_f32(q_vec, k_vec);
                }
                softmax_inplace(&mut scores[ki_start..ki_end]);
            }

            // SAFETY: Each `h` owns disjoint `(qi * num_heads + h) * head_dim` slices in `attn_out`.
            let o_vec = unsafe {
                std::slice::from_raw_parts_mut(ptr.0.add((qi * num_heads + h) * head_dim), head_dim)
            };
            for (ki, &w) in scores.iter().enumerate().take(ki_end).skip(ki_start) {
                if w == 0.0 {
                    continue;
                }
                let slot = if kv_ring_cap > 0 {
                    ki % kv_ring_cap
                } else {
                    ki
                };
                let v_vec = &v_cache[(slot * num_kv_heads + kvh) * head_dim
                    ..(slot * num_kv_heads + kvh + 1) * head_dim];
                axpy_f32(o_vec, v_vec, w);
            }
        }
    });

    attn_out
}

/// Multi-threaded bidirectional vision self-attention (`scaling = 1.0`), skipping padding patches.
#[allow(clippy::too_many_arguments)]
pub fn vision_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    padding_positions: &[bool],
    num_patches: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    num_threads: usize,
) -> Vec<f32> {
    let kv_groups = num_heads / num_kv_heads;
    let valid_keys: Vec<usize> = (0..num_patches)
        .filter(|&ki| !padding_positions[ki])
        .collect();
    let row_stride = num_heads * head_dim;
    let mut attn_out = vec![0.0f32; num_patches * row_stride];
    if valid_keys.is_empty() {
        return attn_out;
    }

    let threads = num_threads.max(1).min(num_patches.max(1));
    let num_chunks = (threads * 2).min(num_patches);
    let chunk_patches = num_patches.div_ceil(num_chunks);
    let out_ptr = SyncMutPtr(attn_out.as_mut_ptr());

    parallel_for(num_chunks, threads, |chunk_idx| {
        let qi_start = chunk_idx * chunk_patches;
        if qi_start >= num_patches {
            return;
        }
        let chunk_len = chunk_patches.min(num_patches - qi_start);
        let ptr = out_ptr;
        // SAFETY: Disjoint patch ranges `[qi_start..qi_start + chunk_len)`.
        let out_chunk = unsafe {
            std::slice::from_raw_parts_mut(ptr.0.add(qi_start * row_stride), chunk_len * row_stride)
        };
        let mut scores = vec![0.0f32; valid_keys.len()];
        for local_qi in 0..chunk_len {
            let qi = qi_start + local_qi;
            if padding_positions[qi] {
                continue;
            }
            for h in 0..num_heads {
                let kvh = h / kv_groups;
                let q_vec =
                    &q[(qi * num_heads + h) * head_dim..(qi * num_heads + h + 1) * head_dim];
                for (idx, &ki) in valid_keys.iter().enumerate() {
                    let k_vec = &k[(ki * num_kv_heads + kvh) * head_dim
                        ..(ki * num_kv_heads + kvh + 1) * head_dim];
                    scores[idx] = dot_f32(q_vec, k_vec);
                }
                softmax_inplace(&mut scores);
                let o_vec = &mut out_chunk[local_qi * row_stride + h * head_dim
                    ..local_qi * row_stride + (h + 1) * head_dim];
                for (idx, &ki) in valid_keys.iter().enumerate() {
                    let w = scores[idx];
                    if w == 0.0 {
                        continue;
                    }
                    let v_vec = &v[(ki * num_kv_heads + kvh) * head_dim
                        ..(ki * num_kv_heads + kvh + 1) * head_dim];
                    axpy_f32(o_vec, v_vec, w);
                }
            }
        }
    });

    attn_out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_nt_matches_naive() {
        let m = 5;
        let n = 19;
        let k = 37;
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let got = matmul_nt(&a, &b, m, n, k, 4);
        for r in 0..m {
            for c in 0..n {
                let mut exp = 0.0f32;
                for i in 0..k {
                    exp += a[r * k + i] * b[c * k + i];
                }
                assert!((got[r * n + c] - exp).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn avx2_quant_matches_scalar_all_types() {
        for (qtype, m, n, k) in [
            (GgmlType::Q4_0, 1, 65, 256),
            (GgmlType::Q4_0, 5, 65, 256),
            (GgmlType::Q8_0, 1, 65, 256),
            (GgmlType::Q8_0, 5, 65, 256),
            (GgmlType::Q4K, 1, 33, 512),
            (GgmlType::BF16, 1, 35, 130),
            (GgmlType::F16, 1, 35, 130),
        ] {
            let rb = qtype.row_bytes(k);
            let mut raw = vec![0u8; n * rb];
            let ts = qtype.type_size();
            for (i, b) in raw.iter_mut().enumerate() {
                let off = i % ts;
                *b = match qtype {
                    GgmlType::BF16 => {
                        if off == 1 {
                            0x3F
                        } else {
                            ((i * 17 + 3) & 0xFF) as u8
                        }
                    }
                    GgmlType::F16 => {
                        if off == 1 {
                            0x38
                        } else {
                            ((i * 19 + 5) & 0xFF) as u8
                        }
                    }
                    GgmlType::Q4K => match off {
                        0 | 2 => 0x00,
                        1 | 3 => 0x34,
                        _ => ((i * 29 + 11) & 0xFF) as u8,
                    },
                    _ => match off {
                        0 => 0x00,
                        1 => 0x38,
                        _ => ((i * 31 + 7) & 0xFF) as u8,
                    },
                };
            }
            let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.03).sin()).collect();
            let got = matmul_nt_quantized(&a, &raw, qtype, m, n, k, 4);
            let mut scratch = vec![0.0f32; k];
            let mut expected_all = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    expected_all[r * n + c] = dot_quantized_row_scalar(
                        &a[r * k..(r + 1) * k],
                        &raw[c * rb..(c + 1) * rb],
                        qtype,
                        &mut scratch,
                    );
                }
            }
            if matches!(qtype, GgmlType::Q4_0 | GgmlType::Q8_0) {
                // Verify exact bit-level agreement with scalar Q8_0-quantized dot product (< 1e-4)
                // AND cosine similarity > 0.9999 vs F32-input scalar reference.
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c")
                {
                    let qi = quantize_inputs_q8_0(&a, m, k, qtype == GgmlType::Q4_0);
                    let nb = k / 32;
                    for r in 0..m {
                        for c in 0..n {
                            let w_row = &raw[c * rb..(c + 1) * rb];
                            let mut ref_q8 = 0.0f32;
                            for b in 0..nb {
                                let dx = qi.ds[r * nb + b];
                                let xq = &qi.qs[r * k + b * 32..r * k + (b + 1) * 32];
                                if qtype == GgmlType::Q4_0 {
                                    let blk = &w_row[b * 18..(b + 1) * 18];
                                    let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                                    let mut isum = 0i32;
                                    for i in 0..16 {
                                        let v0 = (blk[2 + i] & 0x0F) as i32 - 8;
                                        let v1 = (blk[2 + i] >> 4) as i32 - 8;
                                        isum += v0 * xq[i] as i32 + v1 * xq[i + 16] as i32;
                                    }
                                    ref_q8 += (dw * dx) * isum as f32;
                                } else {
                                    let blk = &w_row[b * 34..(b + 1) * 34];
                                    let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                                    let mut isum = 0i32;
                                    for i in 0..32 {
                                        isum += (blk[2 + i] as i8) as i32 * xq[i] as i32;
                                    }
                                    ref_q8 += (dw * dx) * isum as f32;
                                }
                            }
                            let diff = (got[r * n + c] - ref_q8).abs();
                            assert!(
                                diff < 1e-4 + 1e-5 * ref_q8.abs(),
                                "{qtype:?} m={m} [{r},{c}]: avx2={} ref_q8={ref_q8} diff={diff}",
                                got[r * n + c]
                            );
                        }
                    }
                }
                let dot_eg: f64 = got
                    .iter()
                    .zip(expected_all.iter())
                    .map(|(&g, &e)| g as f64 * e as f64)
                    .sum();
                let ng: f64 = got.iter().map(|&g| (g as f64).powi(2)).sum::<f64>().sqrt();
                let ne: f64 = expected_all
                    .iter()
                    .map(|&e| (e as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let cos = dot_eg / (ng * ne + 1e-12);
                assert!(
                    cos > 0.9999,
                    "{qtype:?} m={m}: cosine vs f32 scalar too low: {cos}"
                );
            } else {
                for r in 0..m {
                    for c in 0..n {
                        let expected = expected_all[r * n + c];
                        let diff = (got[r * n + c] - expected).abs();
                        let tol = 1e-3 + 1e-5 * expected.abs();
                        assert!(
                            diff < tol,
                            "{qtype:?} m={m} [{r},{c}]: got={} expected={} diff={diff}",
                            got[r * n + c],
                            expected
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_0_quantization_and_integer_dots_match_exact_integer_math() {
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c"))
        {
            return;
        }
        let k = 256usize;
        let x: Vec<f32> = (0..k)
            .map(|i| ((i as f32) * 0.07 - 3.5).sin() * 2.5)
            .collect();
        let qi = quantize_inputs_q8_0(&x, 1, k, true);
        for b in 0..k / 32 {
            let xb = &x[b * 32..(b + 1) * 32];
            let amax = xb.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            assert!((qi.ds[b] - d).abs() < 1e-6);
            for i in 0..32 {
                let expected = (xb[i] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                assert!(
                    (qi.qs[b * 32 + i] as i32 - expected as i32).abs() <= 1,
                    "block {b} idx {i}: got {} expected {expected}",
                    qi.qs[b * 32 + i]
                );
            }
            for l in 0..8 {
                let s: i32 = (0..4).map(|j| qi.qs[b * 32 + l * 4 + j] as i32).sum();
                assert_eq!(qi.bias[b * 8 + l], 8 * s);
            }
        }
    }

    #[test]
    fn thread_pool_stress_varying_threads() {
        for iter in 0..2000usize {
            let tasks = (iter % 31) + 1;
            let threads = (iter % 16) + 1;
            let sum = AtomicUsize::new(0);
            parallel_for(tasks, threads, |i| {
                sum.fetch_add(i + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::SeqCst), tasks * (tasks + 1) / 2);
        }
    }

    #[test]
    fn thread_pool_recovers_cleanly_from_panics() {
        // Trigger a panic inside a task (may run on caller or worker thread) and verify
        // no UAF/deadlock occurs and subsequent parallel_for calls succeed.
        for panic_idx in [0usize, 1, 7] {
            let res = std::panic::catch_unwind(|| {
                parallel_for(16, 4, |i| {
                    if i == panic_idx {
                        panic!("intentional test panic at {i}");
                    }
                });
            });
            assert!(res.is_err());
        }

        let sum = AtomicUsize::new(0);
        parallel_for(32, 4, |i| {
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::SeqCst), 32 * 33 / 2);
    }

    #[test]
    fn causal_gqa_decode_split_kv_matches_naive_full_and_sliding_ring() {
        let num_heads = 8;
        let num_kv_heads = 2;
        let kv_groups = num_heads / num_kv_heads;
        let head_dim = 64;
        let total_kv = 600;
        let past_len = total_kv - 1;

        let q: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let k_lin: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).cos() * 0.2)
            .collect();
        let v_lin: Vec<f32> = (0..total_kv * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();

        // Reference naive computation
        let naive = |k: &[f32], v: &[f32], sw: Option<usize>, ring_cap: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; num_heads * head_dim];
            let ki_end = (past_len + 1).min(total_kv);
            let ki_start = match sw {
                Some(w) if past_len + 1 > w => past_len + 1 - w,
                _ => 0,
            };
            for h in 0..num_heads {
                let kvh = h / kv_groups;
                let qv = &q[h * head_dim..(h + 1) * head_dim];
                let mut scores = vec![0.0f32; ki_end - ki_start];
                for (j, ki) in (ki_start..ki_end).enumerate() {
                    let slot = if ring_cap > 0 { ki % ring_cap } else { ki };
                    let kv = &k[(slot * num_kv_heads + kvh) * head_dim
                        ..(slot * num_kv_heads + kvh + 1) * head_dim];
                    scores[j] = dot_f32(qv, kv);
                }
                softmax_inplace(&mut scores);
                let ov = &mut out[h * head_dim..(h + 1) * head_dim];
                for (j, ki) in (ki_start..ki_end).enumerate() {
                    let slot = if ring_cap > 0 { ki % ring_cap } else { ki };
                    let vv = &v[(slot * num_kv_heads + kvh) * head_dim
                        ..(slot * num_kv_heads + kvh + 1) * head_dim];
                    axpy_f32(ov, vv, scores[j]);
                }
            }
            out
        };

        // 1. Full attention across multiple threads / splits
        let got_full = causal_gqa_attention(
            &q,
            &k_lin,
            &v_lin,
            1,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
            None,
            0,
            8,
        );
        let exp_full = naive(&k_lin, &v_lin, None, 0);
        for (a, b) in got_full.iter().zip(exp_full.iter()) {
            assert!((a - b).abs() < 1e-5, "full attn mismatch: got {a} exp {b}");
        }

        // 2. Sliding-window ring buffer with wrap-around
        let sw = 256;
        let ring_cap = 320;
        let mut k_ring = vec![0.0f32; ring_cap * num_kv_heads * head_dim];
        let mut v_ring = vec![0.0f32; ring_cap * num_kv_heads * head_dim];
        let kv_dim = num_kv_heads * head_dim;
        for ki in 0..total_kv {
            let slot = ki % ring_cap;
            k_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&k_lin[ki * kv_dim..(ki + 1) * kv_dim]);
            v_ring[slot * kv_dim..(slot + 1) * kv_dim]
                .copy_from_slice(&v_lin[ki * kv_dim..(ki + 1) * kv_dim]);
        }
        let got_sw = causal_gqa_attention(
            &q,
            &k_ring,
            &v_ring,
            1,
            past_len,
            total_kv,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(sw),
            None,
            ring_cap,
            8,
        );
        let exp_sw = naive(&k_ring, &v_ring, Some(sw), ring_cap);
        for (a, b) in got_sw.iter().zip(exp_sw.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "sliding ring mismatch: got {a} exp {b}"
            );
        }
    }
}
