//! Persistent zero-dependency thread pool with lock-free/futex-free hot path.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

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
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        // Prefer Apple Silicon performance cores (`hw.perflevel0.physicalcpu`) so
        // memory-bound GEMV barriers don't stall on efficiency cores (e.g. 2P+4E on A18 Pro).
        for key in [c"hw.perflevel0.physicalcpu", c"hw.physicalcpu"] {
            let mut count: i32 = 0;
            let mut size = std::mem::size_of::<i32>();
            let rc = unsafe {
                sysctlbyname(
                    key.as_ptr(),
                    &mut count as *mut i32 as *mut std::ffi::c_void,
                    &mut size,
                    std::ptr::null(),
                    0,
                )
            };
            if rc == 0 && count > 0 {
                return (count as usize).min(avail).max(1);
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
    num_workers: AtomicUsize,
    shared: Arc<PoolShared>,
    dispatch_lock: Mutex<()>,
}

const MAX_POOL_WORKERS: usize = 255;

fn noop_task(_: usize) {}

fn spawn_pool_worker(shared: Arc<PoolShared>, worker_id: usize, initial_gen: u64) -> bool {
    std::thread::Builder::new()
        .name(format!("gemma4-cpu-{worker_id}"))
        .spawn(move || {
            const WORKER_SPIN_ITERS: usize = 32_768;
            let mut seen_gen = initial_gen;
            loop {
                let mut state = shared.gen_and_active.load(Ordering::Acquire);
                let (mut cur_gen, mut active_workers) = unpack_gen_active(state);
                if cur_gen == seen_gen {
                    for _ in 0..WORKER_SPIN_ITERS {
                        std::hint::spin_loop();
                        state = shared.gen_and_active.load(Ordering::Acquire);
                        (cur_gen, active_workers) = unpack_gen_active(state);
                        if cur_gen != seen_gen {
                            break;
                        }
                    }
                }
                if cur_gen == seen_gen {
                    let mut guard = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                    shared.parked_workers.fetch_add(1, Ordering::SeqCst);
                    loop {
                        state = shared.gen_and_active.load(Ordering::SeqCst);
                        (cur_gen, active_workers) = unpack_gen_active(state);
                        if cur_gen != seen_gen {
                            break;
                        }
                        guard = shared
                            .wake_cv
                            .wait(guard)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    shared.parked_workers.fetch_sub(1, Ordering::Release);
                }
                seen_gen = cur_gen;

                if worker_id < active_workers {
                    // SAFETY: `worker_id < active_workers` for `cur_gen`, so this worker
                    // is counted in `remaining` and the caller cannot overwrite `task`
                    // until `remaining` reaches 0.
                    let task = unsafe { *shared.task.get() };
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                        let idx = shared.next_task.fetch_add(1, Ordering::Relaxed);
                        if idx >= task.num_tasks {
                            break;
                        }
                        // SAFETY: Caller holds `dispatch_lock` and `PoolWaitGuard`
                        // blocks until `remaining == 0` even on unwind.
                        unsafe {
                            (*task.func)(idx);
                        }
                    }));
                    if let Err(payload) = res {
                        let mut slot = shared
                            .worker_panic
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if slot.is_none() {
                            *slot = Some(payload);
                        }
                        shared.has_panic.store(true, Ordering::Release);
                    }
                    if shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1
                        && shared.caller_parked.load(Ordering::SeqCst)
                    {
                        let _g = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                        shared.done_cv.notify_one();
                    }
                }
            }
        })
        .is_ok()
}

impl CpuPool {
    fn new(max_threads: usize) -> Self {
        let target_workers = max_threads.saturating_sub(1).min(MAX_POOL_WORKERS);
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
            if spawn_pool_worker(Arc::clone(&shared), spawned_workers, 0) {
                spawned_workers += 1;
            }
        }

        Self {
            num_workers: AtomicUsize::new(spawned_workers),
            shared,
            dispatch_lock: Mutex::new(()),
        }
    }

    fn parallel_for<F: Fn(usize) + Sync>(&self, num_tasks: usize, threads: usize, f: F) {
        if num_tasks == 0 {
            return;
        }
        let want_threads = threads.min(num_tasks).min(MAX_POOL_WORKERS + 1);
        if want_threads <= 1 {
            for idx in 0..num_tasks {
                f(idx);
            }
            return;
        }

        let _dispatch = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let prev_gen = unpack_gen_active(self.shared.gen_and_active.load(Ordering::Relaxed)).0;

        // Grow the persistent pool on demand if `--threads N` exceeds `default_cpu_threads()`.
        let mut cur_workers = self.num_workers.load(Ordering::Acquire);
        let want_workers = want_threads - 1;
        if want_workers > cur_workers {
            while cur_workers < want_workers {
                if spawn_pool_worker(Arc::clone(&self.shared), cur_workers, prev_gen) {
                    cur_workers += 1;
                } else {
                    break;
                }
            }
            self.num_workers.store(cur_workers, Ordering::Release);
        }

        let use_threads = want_threads.min(cur_workers + 1);
        if use_threads <= 1 {
            drop(_dispatch);
            for idx in 0..num_tasks {
                f(idx);
            }
            return;
        }

        let active_workers = use_threads - 1;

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

/// Raw `*mut f32` wrapper for disjoint-slice writes across `parallel_for` workers.
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr(pub(super) *mut f32);
// SAFETY: Callers guarantee every worker writes only to its own non-overlapping output index range.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}
