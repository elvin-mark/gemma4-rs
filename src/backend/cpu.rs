//! High-performance multi-threaded CPU kernels with a persistent zero-dependency thread pool
//! and runtime-dispatched AVX2+FMA(+F16C) SIMD direct quantized GEMV/GEMM
//! (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::formats::gguf::{dequantize_row, GgmlType};
use crate::formats::safetensors::f16_to_f32;

// ============================================================================
// Persistent Zero-Dependency Thread Pool (eliminates per-matmul OS thread spawns)
// ============================================================================

struct PoolState {
    generation: usize,
    func: *const (dyn Fn(usize) + Sync),
    num_tasks: usize,
    active_workers: usize,
}

// SAFETY: `PoolState.func` is only ever dereferenced by workers `0..active_workers`
// for the exact `generation` in which the caller blocks until `remaining == 0`.
unsafe impl Send for PoolState {}
unsafe impl Sync for PoolState {}

struct PoolShared {
    generation: AtomicUsize,
    next_task: AtomicUsize,
    remaining: AtomicUsize,
    state: Mutex<PoolState>,
    wake_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

struct CpuPool {
    num_workers: usize,
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
}

fn noop_task(_: usize) {}

impl CpuPool {
    fn new(max_threads: usize) -> Self {
        let num_workers = max_threads.saturating_sub(1);
        let noop: &(dyn Fn(usize) + Sync) = &noop_task;
        let shared = Arc::new(PoolShared {
            generation: AtomicUsize::new(0),
            next_task: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            state: Mutex::new(PoolState {
                generation: 0,
                func: noop as *const _,
                num_tasks: 0,
                active_workers: 0,
            }),
            wake_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });

        for worker_id in 0..num_workers {
            let sh = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("gemma4-cpu-{worker_id}"))
                .spawn(move || {
                    let mut seen_gen = 0usize;
                    loop {
                        // Brief spin before parking so back-to-back matmuls wake in ~1 us
                        if sh.generation.load(Ordering::Acquire) == seen_gen {
                            for _ in 0..256 {
                                std::hint::spin_loop();
                                if sh.generation.load(Ordering::Acquire) != seen_gen {
                                    break;
                                }
                            }
                        }

                        // Atomically claim the next generation together with its task snapshot.
                        // Because `seen_gen` is updated to `guard.generation` under the same lock,
                        // no worker can ever execute the same generation twice or miss a generation.
                        let (func_ptr, num_tasks, active_workers) = {
                            let mut guard = sh.state.lock().unwrap();
                            while guard.generation == seen_gen {
                                guard = sh.wake_cv.wait(guard).unwrap();
                            }
                            seen_gen = guard.generation;
                            (guard.func, guard.num_tasks, guard.active_workers)
                        };

                        if worker_id < active_workers {
                            loop {
                                let idx = sh.next_task.fetch_add(1, Ordering::Relaxed);
                                if idx >= num_tasks {
                                    break;
                                }
                                // SAFETY: Caller holds `dispatch_lock` and blocks until `remaining == 0`.
                                unsafe {
                                    (*func_ptr)(idx);
                                }
                            }
                            if sh.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let _g = sh.done_lock.lock().unwrap();
                                sh.done_cv.notify_one();
                            }
                        }
                    }
                });
        }

        Self {
            num_workers,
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
        let _dispatch = self.dispatch_lock.lock().unwrap();

        // Erase lifetime for the duration of this synchronized call only.
        let trait_obj: &(dyn Fn(usize) + Sync) = &f;
        let func_ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(trait_obj) };

        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared
            .remaining
            .store(active_workers, Ordering::Release);

        // Atomically publish task snapshot + generation and wake parked workers
        {
            let mut st = self.shared.state.lock().unwrap();
            let next_gen = st.generation + 1;
            st.generation = next_gen;
            st.func = func_ptr;
            st.num_tasks = num_tasks;
            st.active_workers = active_workers;
            self.shared.generation.store(next_gen, Ordering::Release);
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

        // Wait for all active workers to finish
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            let mut spun = false;
            for _ in 0..256 {
                std::hint::spin_loop();
                if self.shared.remaining.load(Ordering::Acquire) == 0 {
                    spun = true;
                    break;
                }
            }
            if !spun {
                let dg = self.shared.done_lock.lock().unwrap();
                if self.shared.remaining.load(Ordering::Acquire) != 0 {
                    drop(self.shared.done_cv.wait(dg).unwrap());
                }
            }
        }
    }
}

fn global_pool() -> &'static CpuPool {
    static POOL: OnceLock<CpuPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let max_t = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        CpuPool::new(max_t)
    })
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
            matmul_nt_quantized_cols(
                a, b_raw, ggml_type, row_bytes, m, n, k, col_start, col_end, ptr.0,
            );
        }
    });

    out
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
                    matvec_q4_k_avx2(
                        a, b_raw, row_bytes, k, col_start, col_end, out_ptr, has_f16c,
                    );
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

// ============================================================================
// AVX2 + FMA (+ F16C) Quantized GEMV Kernels (2-row unrolled for x-vector reuse)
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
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
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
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
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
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
            for r in 0..m {
                for c in 0..n {
                    let expected = dot_quantized_row_scalar(
                        &a[r * k..(r + 1) * k],
                        &raw[c * rb..(c + 1) * rb],
                        qtype,
                        &mut scratch,
                    );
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
}
