//! Block-autoregressive discrete text diffusion for `DiffusionGemmaForBlockDiffusion`
//! (`google/diffusiongemma-26B-A4B-it`).
//!
//! Implements the two-mode shared-weight architecture:
//! - **Encoder mode**: causal prefill of the prompt and committed blocks into the KV cache
//!   (using `encoder_layer_scalar`).
//! - **Decoder mode**: bidirectional denoising over a fixed-length canvas (`canvas_length = 256`)
//!   with self-conditioning (`self_conditioning` gated MLP over previous step's soft embeddings)
//!   and an **Entropy-Bound Sampler** + **Stable & Confident** adaptive early stopping.

use std::collections::VecDeque;

use crate::backend::cpu::parallel_for;
use crate::backend::Backend;
use crate::error::Result;
use crate::media::{ProcessedAudio, ProcessedImage};
use crate::model::config::DiffusionConfig;
use crate::model::text::{ForwardMode, KvCache};

use super::{multimodal_cache_keys, multimodal_common_prefix, Gemma4Model, SamplingParams};

/// Minimum probability threshold for sparse soft-embedding accumulation.
/// Retains >99.9% of probability mass on both peaked and high-entropy distributions
/// without scanning near-zero tail entries across 262K-vocab embedding tables.
const SELF_COND_MIN_PROB: f32 = 1e-5;

/// Resolved runtime parameters for DiffusionGemma block diffusion.
#[derive(Debug, Clone)]
pub struct ResolvedDiffusionParams {
    pub canvas_length: usize,
    pub max_denoising_steps: usize,
    pub t_min: f32,
    pub t_max: f32,
    pub entropy_bound: f32,
    pub stability_threshold: usize,
    pub confidence_threshold: f32,
}

impl ResolvedDiffusionParams {
    pub fn from_config_and_sampling(cfg: &DiffusionConfig, params: &SamplingParams) -> Self {
        Self {
            canvas_length: cfg.canvas_length.max(1),
            max_denoising_steps: params
                .diffusion_steps
                .unwrap_or(cfg.max_denoising_steps)
                .max(1),
            t_min: params.diffusion_t_min.unwrap_or(cfg.t_min).max(1e-5),
            t_max: params.diffusion_t_max.unwrap_or(cfg.t_max).max(1e-5),
            entropy_bound: params
                .diffusion_entropy_bound
                .unwrap_or(cfg.entropy_bound)
                .max(1e-6),
            stability_threshold: params
                .diffusion_stability_threshold
                .unwrap_or(cfg.stability_threshold),
            confidence_threshold: params
                .diffusion_confidence_threshold
                .unwrap_or(cfg.confidence_threshold),
        }
    }

    /// Linear temperature schedule from `t_max` (at `cur_step = N`) down to `t_min` (approaching 0):
    /// `t = t_min + (t_max - t_min) * (cur_step / max_denoising_steps)`.
    #[inline]
    pub fn temperature_for_step(&self, cur_step: usize) -> f32 {
        let frac = cur_step as f32 / self.max_denoising_steps as f32;
        (self.t_min + (self.t_max - self.t_min) * frac).max(1e-5)
    }
}

/// Per-position summary extracted from a single denoising step's temperature-scaled logits.
struct PositionStepStats {
    argmax: u32,
    sampled: u32,
    entropy: f32,
    /// Sparse top-probability `(token_id, prob)` entries for next-step self-conditioning.
    top_probs: Vec<(u32, f32)>,
}

/// Stateful adaptive stopping criteria matching Hugging Face `StableAndConfidentStoppingCriteria`:
/// - **Stable**: `stability_threshold == 0` OR the last `stability_threshold` argmax canvases all
///   equal the current `argmax_canvas`.
/// - **Confident**: mean per-token entropy across the canvas is strictly below `confidence_threshold`.
pub struct StableAndConfidentStopper {
    stability_threshold: usize,
    confidence_threshold: f32,
    history: VecDeque<Vec<u32>>,
}

impl StableAndConfidentStopper {
    pub fn new(stability_threshold: usize, confidence_threshold: f32) -> Self {
        Self {
            stability_threshold,
            confidence_threshold,
            history: VecDeque::with_capacity(stability_threshold.max(1)),
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
    }

    pub fn should_stop(&mut self, argmax_canvas: &[u32], mean_entropy: f32) -> bool {
        let stable = if self.stability_threshold == 0 {
            true
        } else {
            let is_match = self.history.len() == self.stability_threshold
                && self
                    .history
                    .iter()
                    .all(|prev| prev.as_slice() == argmax_canvas);
            if self.history.len() == self.stability_threshold {
                self.history.pop_front();
            }
            self.history.push_back(argmax_canvas.to_vec());
            is_match
        };
        let confident = mean_entropy < self.confidence_threshold;
        stable && confident
    }
}

/// Xorshift64* PRNG for deterministic uniform canvas initialization and categorical sampling.
#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn next_uniform_f32(state: &mut u64) -> f32 {
    ((xorshift64(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

#[inline]
fn next_uniform_token(state: &mut u64, vocab_size: usize) -> u32 {
    (xorshift64(state) % (vocab_size as u64)) as u32
}

fn initialize_random_canvas(canvas_length: usize, vocab_size: usize, rng: &mut u64) -> Vec<u32> {
    (0..canvas_length)
        .map(|_| next_uniform_token(rng, vocab_size))
        .collect()
}

/// Compute entropy-bound acceptance mask over `entropies`:
/// sort positions ascending by entropy and accept `k` positions satisfying
/// `sum_{i=1..k} H_i - H_k <= entropy_bound`.
pub fn entropy_bound_accept_mask(entropies: &[f32], entropy_bound: f32) -> Vec<bool> {
    let n = entropies.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| entropies[a].total_cmp(&entropies[b]));

    let mut mask = vec![false; n];
    let mut cum = 0.0f32;
    for idx in order {
        let e = entropies[idx];
        cum += e;
        if cum - e <= entropy_bound {
            mask[idx] = true;
        }
    }
    mask
}

/// Process temperature-scaled logits for a single canvas position:
/// computes softmax probabilities, argmax, Shannon entropy, categorical sample, and sparse top-K
/// probabilities for self-conditioning.
fn process_position_logits(raw_row: &[f32], inv_temp: f32, pos_seed: u64) -> PositionStepStats {
    let mut rng = pos_seed;
    let mut max_val = f32::NEG_INFINITY;
    let mut argmax_idx = 0usize;
    for (i, &v) in raw_row.iter().enumerate() {
        let s = v * inv_temp;
        if s > max_val {
            max_val = s;
            argmax_idx = i;
        }
    }

    // Pass 1: compute normalization constant Z = sum_i exp(s_i - max_val)
    let mut sum_exp = 0.0f64;
    for &v in raw_row {
        sum_exp += ((v * inv_temp - max_val) as f64).exp();
    }
    let inv_z = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

    // Pass 2: entropy, categorical sample, and sparse top-K probabilities for self-conditioning
    let u = next_uniform_f32(&mut rng) as f64;
    let mut cdf = 0.0f64;
    let mut sampled_idx = argmax_idx;
    let mut sampled_done = false;
    let mut entropy = 0.0f64;
    let mut top_probs: Vec<(u32, f32)> = Vec::with_capacity(64);

    for (i, &v) in raw_row.iter().enumerate() {
        let p = ((v * inv_temp - max_val) as f64).exp() * inv_z;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
        if !sampled_done {
            cdf += p;
            if cdf >= u {
                sampled_idx = i;
                sampled_done = true;
            }
        }
        let pf = p as f32;
        if pf >= SELF_COND_MIN_PROB {
            top_probs.push((i as u32, pf));
        }
    }

    // Always include at least the argmax token if every probability fell below threshold
    if top_probs.is_empty() {
        top_probs.push((argmax_idx as u32, 1.0));
    }

    PositionStepStats {
        argmax: argmax_idx as u32,
        sampled: sampled_idx as u32,
        entropy: entropy.max(0.0) as f32,
        top_probs,
    }
}

impl Gemma4Model {
    /// Run causal encoder prefill for DiffusionGemma (populates KV cache using `encoder_layer_scalar`).
    pub fn prefill_diffusion_encoder(
        &self,
        chunk: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        cache: &mut KvCache,
    ) -> Result<()> {
        let (emb, ple, vis) = self.prepare_embeddings(chunk, images, audios)?;
        if let Backend::Cuda(cu) = &self.backend {
            self.language_model.forward_cuda_prefill_only_with_mode(
                &emb,
                ple.as_deref(),
                vis.as_deref(),
                chunk.len(),
                cache,
                cu,
                ForwardMode::DiffusionEncoder,
            )?;
        } else {
            let _ = self.language_model.forward_with_mode(
                &emb,
                ple.as_deref(),
                vis.as_deref(),
                chunk.len(),
                cache,
                &self.backend,
                ForwardMode::DiffusionEncoder,
            )?;
        }
        Ok(())
    }

    /// Compute scaled soft embeddings `[canvas_length, hidden_size]` from sparse per-position
    /// `(token_id, prob)` distributions: `sum_v p_v * embed_tokens[v] * sqrt(hidden_size)`.
    fn compute_soft_embeddings(&self, sparse_probs: &[Vec<(u32, f32)>]) -> Vec<f32> {
        let hidden = self.config.text_config.hidden_size;
        let vocab = self.config.text_config.vocab_size;
        let scale = (hidden as f32).sqrt();
        let canvas_len = sparse_probs.len();
        let mut out = vec![0.0f32; canvas_len * hidden];

        let threads = match &self.backend {
            Backend::Cpu { num_threads } => *num_threads,
            _ => std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        }
        .min(canvas_len.max(1));

        let out_ptr = out.as_mut_ptr() as usize;
        parallel_for(canvas_len, threads, |pos| {
            // SAFETY: Each `pos` writes to a disjoint `[pos * hidden .. (pos + 1) * hidden]` slice.
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(pos * hidden), hidden)
            };
            let mut row_tmp = vec![0.0f32; hidden];
            for &(tok, prob) in &sparse_probs[pos] {
                let idx = (tok as usize).min(vocab - 1);
                self.language_model
                    .embed_tokens
                    .lookup_scaled(idx, scale * prob, &mut row_tmp);
                for (d, &s) in dst.iter_mut().zip(row_tmp.iter()) {
                    *d += s;
                }
            }
        });
        out
    }

    /// Compute scaled soft embeddings `[canvas_length, hidden_size]` directly from raw
    /// `[canvas_length, vocab_size]` self-conditioning logits using the same sparse top-K
    /// softmax path used during denoising (exposed for cross-validation).
    pub fn compute_soft_embeddings_from_logits(
        &self,
        logits: &[f32],
        canvas_len: usize,
    ) -> Vec<f32> {
        let vocab_size = self.config.text_config.vocab_size;
        let sparse_probs: Vec<Vec<(u32, f32)>> = (0..canvas_len)
            .map(|pos| {
                let row = &logits[pos * vocab_size..(pos + 1) * vocab_size];
                process_position_logits(row, 1.0, 0).top_probs
            })
            .collect();
        self.compute_soft_embeddings(&sparse_probs)
    }

    /// Run a single DiffusionGemma decoder forward pass over `canvas_ids` with optional
    /// previous-step self-conditioning soft embeddings, returning `[canvas_length, vocab_size]`
    /// soft-capped logits without permanently advancing `cache.seq_len`.
    pub fn forward_diffusion_decoder(
        &self,
        canvas_ids: &[u32],
        soft_embeddings: Option<&[f32]>,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let canvas_len = canvas_ids.len();
        let raw_embeds = self.language_model.embed_ids(canvas_ids);
        let inputs_embeds = self.language_model.apply_self_conditioning(
            &raw_embeds,
            soft_embeddings,
            canvas_len,
            &self.backend,
        );
        let softcap = self.config.text_config.final_logit_softcapping;

        if let Backend::Cuda(cu) = &self.backend {
            match self.language_model.forward_cuda_diffusion_logits(
                &inputs_embeds,
                canvas_len,
                cache,
                &self.lm_head,
                softcap,
                cu,
            ) {
                Ok(logits) => return Ok(logits),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[CUDA fallback diffusion_decoder]: {e}");
                }
            }
        }

        let hidden = self.language_model.forward_with_mode(
            &inputs_embeds,
            None,
            None,
            canvas_len,
            cache,
            &self.backend,
            ForwardMode::DiffusionDecoder,
        )?;
        let mut logits = self
            .backend
            .linear(&hidden, &self.lm_head, None, canvas_len);
        if let Some(cap) = softcap {
            for v in &mut logits {
                *v = (*v / cap).tanh() * cap;
            }
        }
        Ok(logits)
    }

    /// Generate tokens using DiffusionGemma block-autoregressive discrete diffusion,
    /// reusing a persistent `KvCache` + `cached_tokens` prefix across turns.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_diffusion_with_cache<F>(
        &self,
        prompt_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        params: &SamplingParams,
        cache: &mut KvCache,
        cached_tokens: &mut Vec<u32>,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() || params.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let diff_cfg = self
            .config
            .text_config
            .diffusion
            .as_ref()
            .expect("generate_diffusion_with_cache called on non-diffusion model");
        let diff = ResolvedDiffusionParams::from_config_and_sampling(diff_cfg, params);
        let canvas_len = diff.canvas_length;
        let vocab_size = self.config.text_config.vocab_size;

        self.check_ctx_capacity(0, prompt_ids.len())?;

        // Prefix-cache reuse (same logic as autoregressive generation)
        let cache_keys = multimodal_cache_keys(prompt_ids, &self.config, images, audios);
        let (prefill_slice, prefill_keys, mut rem_images, mut rem_audios) = if cache.seq_len
            == cached_tokens.len()
        {
            let (common, skip_imgs, skip_auds) = multimodal_common_prefix(
                prompt_ids,
                &cache_keys,
                cached_tokens,
                &self.config,
                images,
                audios,
            );
            let suffix_len = prompt_ids.len().saturating_sub(common);
            let suffix_has_media = skip_imgs < images.len() || skip_auds < audios.len();
            let batch_fits_ring = !suffix_has_media || cache.can_append_batch(common, suffix_len);
            if batch_fits_ring && cache.try_truncate(common) {
                cached_tokens.truncate(common);
                (
                    &prompt_ids[common..],
                    &cache_keys[common..],
                    &images[skip_imgs..],
                    &audios[skip_auds..],
                )
            } else {
                cache.clear();
                cached_tokens.clear();
                (prompt_ids, cache_keys.as_slice(), images, audios)
            }
        } else {
            cache.clear();
            cached_tokens.clear();
            (prompt_ids, cache_keys.as_slice(), images, audios)
        };

        // 1. Causal encoder prefill of the prompt (chunked on media boundaries)
        const PREFILL_CHUNK: usize = 512;
        let mut offset = 0usize;
        while offset < prefill_slice.len() {
            let end = self.next_prefill_chunk_end(prefill_slice, offset, PREFILL_CHUNK);
            let chunk = &prefill_slice[offset..end];
            let chunk_keys = &prefill_keys[offset..end];
            let (c_imgs, next_imgs, c_auds, next_auds) =
                self.split_chunk_media(chunk, rem_images, rem_audios);
            self.prefill_diffusion_encoder(chunk, c_imgs, c_auds, cache)?;
            cached_tokens.extend_from_slice(chunk_keys);
            offset = end;
            rem_images = next_imgs;
            rem_audios = next_auds;
        }

        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut generated = Vec::new();
        let num_canvases = params.max_new_tokens.div_ceil(canvas_len);
        let num_threads = match &self.backend {
            Backend::Cpu { num_threads } => *num_threads,
            _ => std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        }
        .min(canvas_len.max(1));

        let profile = std::env::var_os("GEMMA4_PROFILE")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false);

        // 2. Outer block-autoregressive canvas loop
        for canvas_idx in 0..num_canvases {
            if cache.seq_len + canvas_len > self.max_ctx_len {
                break;
            }

            let mut current_canvas =
                initialize_random_canvas(canvas_len, vocab_size, &mut rng_state);
            let mut argmax_canvas = current_canvas.clone();
            let mut prev_sparse_probs: Option<Vec<Vec<(u32, f32)>>> = None;
            let mut stopper =
                StableAndConfidentStopper::new(diff.stability_threshold, diff.confidence_threshold);
            let mut steps_run = 0usize;

            // 3. Inner reverse-diffusion denoising loop (N down to 1)
            for cur_step in (1..=diff.max_denoising_steps).rev() {
                steps_run += 1;
                let t_step = std::time::Instant::now();
                let soft_embeds = prev_sparse_probs
                    .as_deref()
                    .map(|sp| self.compute_soft_embeddings(sp));
                let soft_ms = if profile {
                    t_step.elapsed().as_secs_f64() * 1e3
                } else {
                    0.0
                };

                let inv_temp = 1.0 / diff.temperature_for_step(cur_step);
                let step_base_seed = xorshift64(&mut rng_state);

                // GPU-resident fast path on CUDA: keeps `[canvas_len, vocab]` logits in VRAM
                // and copies back only `(argmax, sampled, entropies, top-64 sparse probs)` (~135 KB).
                let (new_argmax, denoiser_canvas, entropies, next_sparse_probs) =
                    if let Backend::Cuda(cu) = &self.backend {
                        let t_sc = std::time::Instant::now();
                        let raw_embeds = self.language_model.embed_ids(&current_canvas);
                        let inputs_embeds = self.language_model.apply_self_conditioning(
                            &raw_embeds,
                            soft_embeds.as_deref(),
                            canvas_len,
                            &self.backend,
                        );
                        let sc_ms = if profile {
                            t_sc.elapsed().as_secs_f64() * 1e3
                        } else {
                            0.0
                        };
                        let u_rand: Vec<f32> = (0..canvas_len)
                            .map(|pos| {
                                let mut s = step_base_seed
                                    .wrapping_add((pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                next_uniform_f32(&mut s)
                            })
                            .collect();
                        let res = self.language_model.forward_cuda_diffusion_step(
                            &inputs_embeds,
                            canvas_len,
                            cache,
                            &self.lm_head,
                            self.config.text_config.final_logit_softcapping,
                            &u_rand,
                            inv_temp,
                            cu,
                            profile && steps_run <= 3,
                        )?;
                        if profile && steps_run <= 3 {
                            eprintln!(
                                "[diffusion-prof] step {steps_run}/{}: soft_emb={soft_ms:.1}ms self_cond={sc_ms:.1}ms total_step={:.1}ms",
                                diff.max_denoising_steps,
                                t_step.elapsed().as_secs_f64() * 1e3
                            );
                        }
                        res
                    } else {
                        let raw_logits = self.forward_diffusion_decoder(
                            &current_canvas,
                            soft_embeds.as_deref(),
                            cache,
                        )?;

                        // Process all `canvas_len` vocab distributions in parallel on CPU
                        let mut stats: Vec<Option<PositionStepStats>> =
                            (0..canvas_len).map(|_| None).collect();
                        let stats_ptr = stats.as_mut_ptr() as usize;
                        parallel_for(canvas_len, num_threads, |pos| {
                            let row = &raw_logits[pos * vocab_size..(pos + 1) * vocab_size];
                            let pos_seed = step_base_seed
                                .wrapping_add((pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                            let st = process_position_logits(row, inv_temp, pos_seed);
                            // SAFETY: Each `pos` writes to its own distinct slot in `stats`.
                            unsafe {
                                *(stats_ptr as *mut Option<PositionStepStats>).add(pos) = Some(st);
                            }
                        });

                        let mut new_argmax = Vec::with_capacity(canvas_len);
                        let mut denoiser_canvas = Vec::with_capacity(canvas_len);
                        let mut entropies = Vec::with_capacity(canvas_len);
                        let mut next_sparse_probs = Vec::with_capacity(canvas_len);
                        for st in stats.into_iter().flatten() {
                            new_argmax.push(st.argmax);
                            denoiser_canvas.push(st.sampled);
                            entropies.push(st.entropy);
                            next_sparse_probs.push(st.top_probs);
                        }
                        (new_argmax, denoiser_canvas, entropies, next_sparse_probs)
                    };

                // Entropy-bound acceptance + uniform renoising of non-accepted positions
                let accept_mask = entropy_bound_accept_mask(&entropies, diff.entropy_bound);
                let mut next_canvas = Vec::with_capacity(canvas_len);
                for pos in 0..canvas_len {
                    if accept_mask[pos] {
                        next_canvas.push(denoiser_canvas[pos]);
                    } else {
                        next_canvas.push(next_uniform_token(&mut rng_state, vocab_size));
                    }
                }

                let mean_entropy = entropies.iter().sum::<f32>() / canvas_len as f32;
                let stop_now = stopper.should_stop(&new_argmax, mean_entropy);

                argmax_canvas = new_argmax;
                current_canvas = next_canvas;
                prev_sparse_probs = Some(next_sparse_probs);

                if stop_now {
                    break;
                }
            }
            if profile {
                eprintln!(
                    "[diffusion-prof] canvas {canvas_idx} finished in {steps_run}/{} steps",
                    diff.max_denoising_steps
                );
            }

            // 4. Emit finalized canvas tokens up to EOS / max_new_tokens / callback stop
            let mut hit_eos = false;
            let mut stopped_by_cb = false;
            for &tok in &argmax_canvas {
                if self.config.eos_token_ids.contains(&tok) {
                    hit_eos = true;
                    break;
                }
                if generated.len() >= params.max_new_tokens {
                    break;
                }
                generated.push(tok);
                if !on_token(tok) {
                    stopped_by_cb = true;
                    break;
                }
            }

            if hit_eos || stopped_by_cb || generated.len() >= params.max_new_tokens {
                break;
            }

            // 5. Commit the finalized block into the encoder KV cache before the next canvas
            if canvas_idx + 1 < num_canvases && cache.seq_len + canvas_len <= self.max_ctx_len {
                self.prefill_diffusion_encoder(&argmax_canvas, &[], &[], cache)?;
                cached_tokens.extend_from_slice(&argmax_canvas);
            }
        }

        Ok(generated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_temperature_schedule_decays_from_tmax_to_tmin() {
        let p = ResolvedDiffusionParams {
            canvas_length: 16,
            max_denoising_steps: 4,
            t_min: 0.4,
            t_max: 0.8,
            entropy_bound: 0.1,
            stability_threshold: 1,
            confidence_threshold: 0.005,
        };
        assert!((p.temperature_for_step(4) - 0.8).abs() < 1e-6);
        assert!((p.temperature_for_step(2) - 0.6).abs() < 1e-6);
        assert!((p.temperature_for_step(1) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn entropy_bound_accepts_lowest_entropy_prefix() {
        // Sorted entropies: [0.01 (idx 2), 0.04 (idx 0), 0.08 (idx 3), 0.50 (idx 1)]
        // cum - e:
        //   idx 2: 0.01 - 0.01 = 0.00 <= 0.10 -> accept
        //   idx 0: 0.05 - 0.04 = 0.01 <= 0.10 -> accept
        //   idx 3: 0.13 - 0.08 = 0.05 <= 0.10 -> accept
        //   idx 1: 0.63 - 0.50 = 0.13 >  0.10 -> reject
        let mask = entropy_bound_accept_mask(&[0.04, 0.50, 0.01, 0.08], 0.10);
        assert_eq!(mask, vec![true, false, true, true]);
    }

    #[test]
    fn stable_and_confident_stopper_requires_both_conditions() {
        let mut s = StableAndConfidentStopper::new(2, 0.01);
        let a = vec![10, 20, 30];
        let b = vec![10, 20, 31];
        // History empty -> not stable even if confident
        assert!(!s.should_stop(&a, 0.001));
        // Only 1 matching entry in history -> not yet 2
        assert!(!s.should_stop(&a, 0.001));
        // 2 matching entries in history, but not confident
        assert!(!s.should_stop(&a, 0.05));
        // 2 matching entries AND confident -> stop!
        assert!(s.should_stop(&a, 0.002));
        // Changed canvas breaks stability
        assert!(!s.should_stop(&b, 0.001));
    }

    #[test]
    fn process_position_logits_peaked_distribution_has_near_zero_entropy() {
        let mut logits = vec![-20.0f32; 128];
        logits[42] = 20.0;
        let st = process_position_logits(&logits, 1.0, 12345);
        assert_eq!(st.argmax, 42);
        assert_eq!(st.sampled, 42);
        assert!(st.entropy < 1e-5, "entropy was {}", st.entropy);
        assert_eq!(st.top_probs.len(), 1);
        assert_eq!(st.top_probs[0].0, 42);
        assert!((st.top_probs[0].1 - 1.0).abs() < 1e-5);
    }
}
