//! Sampling parameters, autoregressive generation, constrained decoding, and MTP speculative decoding.

use crate::backend::cpu::softmax_inplace;
use crate::backend::Backend;
use crate::error::Result;
use crate::media::{ProcessedAudio, ProcessedImage};
use crate::model::constrained::ConstrainedDecoder;
use crate::model::mtp::Gemma4MtpDrafter;
use crate::model::text::KvCache;

use super::{multimodal_cache_keys, multimodal_common_prefix, Gemma4Model};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub mtp_steps: usize,
    /// Optional DiffusionGemma overrides (`None` uses model/generation_config defaults).
    pub diffusion_steps: Option<usize>,
    pub diffusion_entropy_bound: Option<f32>,
    pub diffusion_t_min: Option<f32>,
    pub diffusion_t_max: Option<f32>,
    pub diffusion_confidence_threshold: Option<f32>,
    pub diffusion_stability_threshold: Option<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0, // greedy by default
            top_p: 0.95,
            top_k: 40,
            seed: 42,
            mtp_steps: 4,
            diffusion_steps: None,
            diffusion_entropy_bound: None,
            diffusion_t_min: None,
            diffusion_t_max: None,
            diffusion_confidence_threshold: None,
            diffusion_stability_threshold: None,
        }
    }
}

impl Gemma4Model {
    /// Generate tokens autoregressively, invoking `on_token(token_id)` for each generated token.
    /// Automatically uses lossless MTP speculative decoding when an MTP drafter is attached.
    /// Run hidden-state prefill only (no `lm_head` projection) for an intermediate chunk.
    fn prefill_hidden_only(
        &self,
        chunk: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        cache: &mut KvCache,
    ) -> Result<()> {
        let (emb, ple, vis) = self.prepare_embeddings(chunk, images, audios)?;
        if let Backend::Cuda(cu) = &self.backend {
            self.language_model.forward_cuda_prefill_only(
                &emb,
                ple.as_deref(),
                vis.as_deref(),
                chunk.len(),
                cache,
                cu,
            )?;
        } else {
            let _ = self.language_model.forward(
                &emb,
                ple.as_deref(),
                vis.as_deref(),
                chunk.len(),
                cache,
                &self.backend,
            )?;
        }
        Ok(())
    }

    /// Compute the end index of the next prefill chunk (`<= PREFILL_CHUNK` unless a single
    /// contiguous media block is larger) without splitting any image/video/audio block.
    pub fn next_prefill_chunk_end(&self, ids: &[u32], offset: usize, max_chunk: usize) -> usize {
        next_prefill_chunk_end_with_ids(
            ids,
            offset,
            max_chunk,
            self.config.image_token_id,
            self.config.video_token_id,
            self.config.audio_token_id,
        )
    }

    pub(crate) fn split_chunk_media<'a>(
        &self,
        chunk: &[u32],
        rem_images: &'a [ProcessedImage],
        rem_audios: &'a [ProcessedAudio],
    ) -> (
        &'a [ProcessedImage],
        &'a [ProcessedImage],
        &'a [ProcessedAudio],
        &'a [ProcessedAudio],
    ) {
        let img_id = self.config.image_token_id;
        let aud_id = self.config.audio_token_id;
        let need_img: usize = chunk.iter().filter(|&&id| id == img_id).count();
        let need_aud: usize = chunk.iter().filter(|&&id| id == aud_id).count();
        let mut img_take = 0usize;
        let mut img_toks = 0usize;
        while img_take < rem_images.len() && img_toks < need_img {
            img_toks += rem_images[img_take].num_soft_tokens;
            img_take += 1;
        }
        let mut aud_take = 0usize;
        let mut aud_toks = 0usize;
        while aud_take < rem_audios.len() && aud_toks < need_aud {
            aud_toks += rem_audios[aud_take].num_soft_tokens;
            aud_take += 1;
        }
        (
            &rem_images[..img_take],
            &rem_images[img_take..],
            &rem_audios[..aud_take],
            &rem_audios[aud_take..],
        )
    }

    pub fn generate<F>(
        &self,
        prompt_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        params: &SamplingParams,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32),
    {
        if self.config.text_config.is_diffusion() {
            let mut cache = self.new_cache();
            let mut cached_tokens = Vec::new();
            return self.generate_diffusion_with_cache(
                prompt_ids,
                images,
                audios,
                params,
                &mut cache,
                &mut cached_tokens,
                |tok| {
                    on_token(tok);
                    true
                },
            );
        }

        if let Some(drafter) = &self.mtp_drafter {
            if params.mtp_steps > 0 {
                return self
                    .generate_with_mtp(drafter, prompt_ids, images, audios, params, on_token);
            }
        }

        let mut cache = self.new_cache();
        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut generated = Vec::new();

        if prompt_ids.is_empty() {
            return Ok(generated);
        }
        self.check_ctx_capacity(0, prompt_ids.len())?;

        const PREFILL_CHUNK: usize = 512;
        let mut prefill_start = 0usize;
        let mut rem_images = images;
        let mut rem_audios = audios;
        if prompt_ids.len() > PREFILL_CHUNK {
            loop {
                let end = self.next_prefill_chunk_end(prompt_ids, prefill_start, PREFILL_CHUNK);
                if end >= prompt_ids.len() {
                    break;
                }
                let chunk = &prompt_ids[prefill_start..end];
                let (c_imgs, next_imgs, c_auds, next_auds) =
                    self.split_chunk_media(chunk, rem_images, rem_audios);
                self.prefill_hidden_only(chunk, c_imgs, c_auds, &mut cache)?;
                prefill_start = end;
                rem_images = next_imgs;
                rem_audios = next_auds;
            }
        }
        let tail_prompt = &prompt_ids[prefill_start..];

        if params.temperature <= 0.0 {
            let mut next_id =
                self.forward_greedy_next_token(tail_prompt, rem_images, rem_audios, &mut cache)?;
            for step in 0..params.max_new_tokens {
                if self.config.eos_token_ids.contains(&next_id) {
                    break;
                }
                generated.push(next_id);
                on_token(next_id);
                if step + 1 < params.max_new_tokens && cache.seq_len < self.max_ctx_len {
                    next_id = self.forward_greedy_next_token(&[next_id], &[], &[], &mut cache)?;
                } else {
                    break;
                }
            }
            return Ok(generated);
        }

        // Prefill
        let mut logits = self.forward(tail_prompt, rem_images, rem_audios, &mut cache, false)?;

        for step in 0..params.max_new_tokens {
            let next_id = sample_token(&mut logits, params, &mut rng_state);
            if self.config.eos_token_ids.contains(&next_id) {
                break;
            }
            generated.push(next_id);
            on_token(next_id);

            // Decode next single token using KV cache (skip extra unused forward on last token)
            if step + 1 < params.max_new_tokens && cache.seq_len < self.max_ctx_len {
                logits = self.forward(&[next_id], &[], &[], &mut cache, false)?;
            } else {
                break;
            }
        }

        Ok(generated)
    }

    /// Generate tokens reusing a persistent `KvCache` + `cached_tokens` prefix across turns
    /// (e.g. multi-turn coding agent loops in `gemma4 serve`).
    ///
    /// `on_token(token_id)` returns `true` to continue generating or `false` to stop early
    /// (e.g. when a `stop` sequence is matched or the client disconnects).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_cache<F>(
        &self,
        prompt_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        params: &SamplingParams,
        cache: &mut KvCache,
        cached_tokens: &mut Vec<u32>,
        on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_with_cache_constrained(
            prompt_ids,
            images,
            audios,
            params,
            cache,
            cached_tokens,
            None,
            on_token,
        )
    }

    /// Generate tokens reusing a persistent `KvCache` + `cached_tokens` prefix across turns,
    /// with an optional JSON / JSON Schema `ConstrainedDecoder` for structured outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_cache_constrained<F>(
        &self,
        prompt_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        params: &SamplingParams,
        cache: &mut KvCache,
        cached_tokens: &mut Vec<u32>,
        mut constrained: Option<&mut ConstrainedDecoder<'_>>,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() || params.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        if self.config.text_config.is_diffusion() {
            return self.generate_diffusion_with_cache(
                prompt_ids,
                images,
                audios,
                params,
                cache,
                cached_tokens,
                on_token,
            );
        }
        self.check_ctx_capacity(0, prompt_ids.len())?;

        // Reuse the shared KV prefix for both pure-text and multimodal prompts (via content-hashed
        // media cache keys) whenever sliding-window ring buffers remain intact.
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

        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut generated = Vec::new();

        // Chunk long prefills (text-only AND multimodal) into ~512-token slices aligned to media
        // boundaries so CUDA/Metal/Vulkan activation scratch VRAM stays bounded.
        const PREFILL_CHUNK: usize = 512;
        let mut offset = 0usize;
        if prefill_slice.len() > PREFILL_CHUNK {
            loop {
                let end = self.next_prefill_chunk_end(prefill_slice, offset, PREFILL_CHUNK);
                if end >= prefill_slice.len() {
                    break;
                }
                let chunk = &prefill_slice[offset..end];
                let chunk_keys = &prefill_keys[offset..end];
                let (c_imgs, next_imgs, c_auds, next_auds) =
                    self.split_chunk_media(chunk, rem_images, rem_audios);
                self.prefill_hidden_only(chunk, c_imgs, c_auds, cache)?;
                cached_tokens.extend_from_slice(chunk_keys);
                offset = end;
                rem_images = next_imgs;
                rem_audios = next_auds;
            }
        }
        let (final_prefill, final_prefill_keys) =
            (&prefill_slice[offset..], &prefill_keys[offset..]);

        // Fast unconstrained greedy path (uses on-GPU argmax + CUDA Graphs when available)
        if params.temperature <= 0.0 && constrained.is_none() {
            let mut next_id =
                self.forward_greedy_next_token(final_prefill, rem_images, rem_audios, cache)?;
            cached_tokens.extend_from_slice(final_prefill_keys);

            for step in 0..params.max_new_tokens {
                if self.config.eos_token_ids.contains(&next_id) {
                    break;
                }
                generated.push(next_id);
                if !on_token(next_id) {
                    break;
                }
                if step + 1 < params.max_new_tokens && cache.seq_len < self.max_ctx_len {
                    let prev = next_id;
                    next_id = self.forward_greedy_next_token(&[prev], &[], &[], cache)?;
                    cached_tokens.push(prev);
                } else {
                    break;
                }
            }
            return Ok(generated);
        }

        let mut logits = self.forward(final_prefill, rem_images, rem_audios, cache, false)?;
        cached_tokens.extend_from_slice(final_prefill_keys);

        for step in 0..params.max_new_tokens {
            let next_id = match constrained.as_deref_mut() {
                Some(dec) => {
                    let id = if params.temperature <= 0.0 {
                        dec.pick_greedy(&logits)
                    } else {
                        dec.mask_logits(&mut logits);
                        sample_token(&mut logits, params, &mut rng_state)
                    };
                    dec.accept_token(id);
                    id
                }
                None => sample_token(&mut logits, params, &mut rng_state),
            };
            if self.config.eos_token_ids.contains(&next_id) {
                break;
            }
            generated.push(next_id);
            if !on_token(next_id) {
                break;
            }
            if step + 1 < params.max_new_tokens && cache.seq_len < self.max_ctx_len {
                logits = self.forward(&[next_id], &[], &[], cache, false)?;
                cached_tokens.push(next_id);
            } else {
                break;
            }
        }

        Ok(generated)
    }

    /// Lossless speculative decoding using an attached `Gemma4MtpDrafter`.
    fn generate_with_mtp<F>(
        &self,
        drafter: &Gemma4MtpDrafter,
        prompt_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        params: &SamplingParams,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32),
    {
        let mut cache = self.new_cache();
        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut generated = Vec::new();

        if prompt_ids.is_empty() || params.max_new_tokens == 0 {
            return Ok(generated);
        }
        self.check_ctx_capacity(0, prompt_ids.len())?;

        let hidden = self.config.text_config.hidden_size;
        let vocab = self.config.text_config.vocab_size;

        // 1. Target prefill (chunked for long text-only prompts to bound scratch VRAM)
        const PREFILL_CHUNK: usize = 512;
        let mut prefill_start = 0usize;
        if images.is_empty() && audios.is_empty() && prompt_ids.len() > PREFILL_CHUNK {
            while prompt_ids.len() - prefill_start > PREFILL_CHUNK {
                let chunk = &prompt_ids[prefill_start..prefill_start + PREFILL_CHUNK];
                self.prefill_hidden_only(chunk, &[], &[], &mut cache)?;
                prefill_start += PREFILL_CHUNK;
            }
        }
        let (mut logits, mut h_state) = self.forward_with_hidden(
            &prompt_ids[prefill_start..],
            images,
            audios,
            &mut cache,
            false,
        )?;
        let mut cur_tok = sample_token(&mut logits, params, &mut rng_state);
        if self.config.eos_token_ids.contains(&cur_tok) {
            return Ok(generated);
        }
        generated.push(cur_tok);
        on_token(cur_tok);

        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut verify_steps = 0usize;

        while generated.len() < params.max_new_tokens && cache.seq_len < self.max_ctx_len {
            let remaining = params.max_new_tokens - generated.len();
            let ctx_rem = self.max_ctx_len.saturating_sub(cache.seq_len);
            let k_steps = params
                .mtp_steps
                .min(remaining)
                .min(ctx_rem.saturating_sub(1));
            let base_pos = cache.seq_len;

            // 2. Draft K tokens with the MTP assistant
            let mut draft_tokens = Vec::with_capacity(k_steps);
            let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(k_steps);
            let mut d_tok = cur_tok;
            let mut d_h = h_state.clone();

            for step in 0..k_steps {
                let emb = self.language_model.embed_ids(&[d_tok]);
                let (next_d, h_next) = if params.temperature <= 0.0 {
                    drafter.forward_greedy(&emb, &d_h, base_pos + step, &cache, &self.backend)
                } else {
                    let (mut d_logits, h_next) =
                        drafter.forward(&emb, &d_h, base_pos + step, 1, &cache, &self.backend);
                    let probs = logits_to_probs(&mut d_logits, params);
                    let tok = sample_from_probs(&probs, &mut rng_state);
                    draft_probs.push(probs);
                    (tok, h_next)
                };
                draft_tokens.push(next_d);
                d_tok = next_d;
                d_h = h_next;
            }
            total_drafted += k_steps;
            verify_steps += 1;

            // 3. Single batched target verification forward over [cur_tok, d_1, ..., d_K]
            let mut verify_ids = Vec::with_capacity(1 + k_steps);
            verify_ids.push(cur_tok);
            verify_ids.extend_from_slice(&draft_tokens);

            // 4. Lossless accept/reject
            let mut accepted = 0usize;
            let mut next_tok = 0u32;
            let mut hit_eos = false;
            let all_hidden: Vec<f32>;

            if params.temperature <= 0.0 {
                // Fast greedy CUDA verification: argmax on GPU (copies ~20 bytes instead of 5.2 MB!)
                let (t_tokens, h_out) = if let Backend::Cuda(cu) = &self.backend {
                    let (inputs_embeds, token_ple, vis_opt) =
                        self.prepare_embeddings(&verify_ids, &[], &[])?;
                    match self.language_model.forward_cuda_greedy_batch_with_hidden(
                        &inputs_embeds,
                        token_ple.as_deref(),
                        vis_opt.as_deref(),
                        verify_ids.len(),
                        &mut cache,
                        &self.lm_head,
                        cu,
                    ) {
                        Ok(pair) => pair,
                        Err(e) => {
                            eprintln!("[CUDA fallback mtp_verify]: {e}");
                            let (all_logits, h_out) =
                                self.forward_with_hidden(&verify_ids, &[], &[], &mut cache, true)?;
                            let toks: Vec<u32> = (0..verify_ids.len())
                                .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                                .collect();
                            (toks, h_out)
                        }
                    }
                } else {
                    let (all_logits, h_out) =
                        self.forward_with_hidden(&verify_ids, &[], &[], &mut cache, true)?;
                    let toks: Vec<u32> = (0..verify_ids.len())
                        .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                        .collect();
                    (toks, h_out)
                };
                all_hidden = h_out;

                for (j, &dt) in draft_tokens.iter().enumerate() {
                    let t_tok = t_tokens[j];
                    if t_tok == dt {
                        accepted += 1;
                        if self.config.eos_token_ids.contains(&dt) {
                            hit_eos = true;
                            break;
                        }
                        generated.push(dt);
                        on_token(dt);
                        if generated.len() >= params.max_new_tokens {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        next_tok = t_tok;
                        break;
                    }
                }
                if !hit_eos && accepted == k_steps {
                    next_tok = t_tokens[k_steps];
                }
            } else {
                let (mut all_logits, h_out) =
                    self.forward_with_hidden(&verify_ids, &[], &[], &mut cache, true)?;
                all_hidden = h_out;
                for (j, &dt) in draft_tokens.iter().enumerate() {
                    let p_t = logits_to_probs(&mut all_logits[j * vocab..(j + 1) * vocab], params);
                    let p_d = &draft_probs[j];
                    let ratio = if p_d[dt as usize] > 0.0 {
                        (p_t[dt as usize] / p_d[dt as usize]).min(1.0)
                    } else {
                        1.0
                    };
                    if rand_f32(&mut rng_state) < ratio {
                        accepted += 1;
                        if self.config.eos_token_ids.contains(&dt) {
                            hit_eos = true;
                            break;
                        }
                        generated.push(dt);
                        on_token(dt);
                        if generated.len() >= params.max_new_tokens {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        let mut residual: Vec<f32> = p_t
                            .iter()
                            .zip(p_d.iter())
                            .map(|(&a, &b)| (a - b).max(0.0))
                            .collect();
                        let sum: f32 = residual.iter().sum();
                        if sum > 0.0 {
                            for v in &mut residual {
                                *v /= sum;
                            }
                            next_tok = sample_from_probs(&residual, &mut rng_state);
                        } else {
                            next_tok = sample_from_probs(&p_t, &mut rng_state);
                        }
                        break;
                    }
                }
                if !hit_eos && accepted == k_steps {
                    let p_bonus = logits_to_probs(
                        &mut all_logits[k_steps * vocab..(k_steps + 1) * vocab],
                        params,
                    );
                    next_tok = sample_from_probs(&p_bonus, &mut rng_state);
                }
            }

            total_accepted += accepted;
            if hit_eos || self.config.eos_token_ids.contains(&next_tok) {
                break;
            }

            generated.push(next_tok);
            on_token(next_tok);

            // Keep KV entries for [cur_tok, d_1, ..., d_accepted] and advance state
            cache.truncate(base_pos + accepted + 1);
            h_state = all_hidden[accepted * hidden..(accepted + 1) * hidden].to_vec();
            cur_tok = next_tok;
        }

        if total_drafted > 0 && verify_steps > 0 {
            let rate = 100.0 * (total_accepted as f64) / (total_drafted as f64);
            let avg_tok = (generated.len().saturating_sub(1) as f64) / (verify_steps as f64);
            eprintln!(
                "MTP: accepted {total_accepted}/{total_drafted} draft tokens ({rate:.1}%, {avg_tok:.2} tok/verify)"
            );
        }

        Ok(generated)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn rand_f32(rng: &mut u64) -> f32 {
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    ((*rng).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)
}

pub(super) fn logits_to_probs(logits: &mut [f32], params: &SamplingParams) -> Vec<f32> {
    let inv_t = 1.0 / params.temperature.max(1e-6);
    for v in logits.iter_mut() {
        *v *= inv_t;
    }
    softmax_inplace(logits);

    let need_top_k = params.top_k > 0 && params.top_k < logits.len();
    let need_top_p = params.top_p > 0.0 && params.top_p < 1.0;
    if !need_top_k && !need_top_p {
        return logits.to_vec();
    }

    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    if need_top_k {
        let k = params.top_k;
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    if need_top_p {
        let mut cum = 0.0f32;
        let mut keep = pairs.len();
        for (i, &(_, p)) in pairs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        pairs.truncate(keep);
    }

    let total: f32 = pairs.iter().map(|(_, p)| *p).sum();
    let mut probs = vec![0.0f32; logits.len()];
    if total > 0.0 {
        let inv_total = 1.0 / total;
        for &(idx, p) in &pairs {
            probs[idx] = p * inv_total;
        }
    } else if let Some(&(idx, _)) = pairs.first() {
        probs[idx] = 1.0;
    }
    probs
}

fn sample_from_probs(probs: &[f32], rng: &mut u64) -> u32 {
    let r = rand_f32(rng);
    let mut target = r;
    for (idx, &p) in probs.iter().enumerate() {
        target -= p;
        if target <= 0.0 {
            return idx as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

fn sample_token(logits: &mut [f32], params: &SamplingParams, rng: &mut u64) -> u32 {
    if params.temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let inv_t = 1.0 / params.temperature;
    for v in logits.iter_mut() {
        *v *= inv_t;
    }
    softmax_inplace(logits);

    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    if params.top_k > 0 && params.top_k < pairs.len() {
        let k = params.top_k;
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut cum = 0.0f32;
    let mut keep = pairs.len();
    for (i, &(_, p)) in pairs.iter().enumerate() {
        cum += p;
        if cum >= params.top_p {
            keep = i + 1;
            break;
        }
    }
    pairs.truncate(keep);
    let total: f32 = pairs.iter().map(|(_, p)| *p).sum();

    // xorshift64*
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let r = ((*rng).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
    let mut target = r * total;
    for &(idx, p) in &pairs {
        target -= p;
        if target <= 0.0 {
            return idx as u32;
        }
    }
    pairs.first().map(|&(idx, _)| idx as u32).unwrap_or(0)
}

fn next_prefill_chunk_end_with_ids(
    ids: &[u32],
    offset: usize,
    max_chunk: usize,
    img_id: u32,
    vid_id: u32,
    aud_id: u32,
) -> usize {
    let target = (offset + max_chunk).min(ids.len());
    if target >= ids.len() {
        return ids.len();
    }
    let is_media = |id: u32| id == img_id || id == vid_id || id == aud_id;
    let cur = ids[target];
    if is_media(cur) && target > offset && ids[target - 1] == cur {
        let mut run_start = target;
        while run_start > offset && ids[run_start - 1] == cur {
            run_start -= 1;
        }
        if run_start > offset {
            return run_start;
        }
        let mut run_end = target;
        while run_end < ids.len() && ids[run_end] == cur {
            run_end += 1;
        }
        return run_end;
    }
    target
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multimodal_prefill_chunking_never_splits_media_blocks() {
        const IMG: u32 = 999;
        // 400 text + 280 image + 100 text = 780 tokens; max_chunk = 512
        let mut ids = vec![10u32; 400];
        ids.extend(std::iter::repeat_n(IMG, 280));
        ids.extend(std::iter::repeat_n(20u32, 100));

        // First chunk must back up to 400 (before the image block) instead of splitting at 512
        let e1 = next_prefill_chunk_end_with_ids(&ids, 0, 512, IMG, 998, 997);
        assert_eq!(e1, 400);
        // Second chunk covers the full image block + remaining 100 text tokens (380 <= 512)
        let e2 = next_prefill_chunk_end_with_ids(&ids, e1, 512, IMG, 998, 997);
        assert_eq!(e2, 780);

        // Single oversized image block (700 > 512) starting at offset 0 must stay intact in one chunk
        let mut big = vec![IMG; 700];
        big.extend(std::iter::repeat_n(30u32, 50));
        let b1 = next_prefill_chunk_end_with_ids(&big, 0, 512, IMG, 998, 997);
        assert_eq!(b1, 700);
        let b2 = next_prefill_chunk_end_with_ids(&big, b1, 512, IMG, 998, 997);
        assert_eq!(b2, 750);
    }
}
