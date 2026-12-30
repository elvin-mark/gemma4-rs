//! Sampling parameters, autoregressive generation, constrained decoding, and MTP speculative decoding.

use std::collections::HashMap;

use crate::backend::cpu::softmax_inplace;
use crate::backend::Backend;
use crate::error::Result;
use crate::media::{ProcessedAudio, ProcessedImage};
use crate::model::constrained::ConstrainedDecoder;
use crate::model::mtp::Gemma4MtpDrafter;
use crate::model::text::KvCache;

use super::{multimodal_cache_keys, multimodal_common_prefix, Gemma4Model};

/// Summary statistics from a greedy MTP speculative decode benchmark run.
#[derive(Debug, Clone, Copy, Default)]
pub struct MtpBenchStats {
    pub generated: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub verify_steps: usize,
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    pub mtp_steps: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0, // greedy by default
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
            mtp_steps: 4,
        }
    }
}

impl SamplingParams {
    /// Returns `true` when any repetition, presence, or frequency penalty is non-neutral.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > 1e-6
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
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
        } else if let Backend::Metal(mt) = &self.backend {
            self.language_model.forward_metal_prefill_only(
                &emb,
                ple.as_deref(),
                vis.as_deref(),
                chunk.len(),
                cache,
                mt,
            )?;
        } else if let Backend::Vulkan(vk) = &self.backend {
            self.language_model.forward_vulkan_prefill_only(
                &emb,
                ple.as_deref(),
                vis.as_deref(),
                chunk.len(),
                cache,
                vk,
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
    fn next_prefill_chunk_end(&self, ids: &[u32], offset: usize, max_chunk: usize) -> usize {
        next_prefill_chunk_end_with_ids(
            ids,
            offset,
            max_chunk,
            self.config.image_token_id,
            self.config.video_token_id,
            self.config.audio_token_id,
        )
    }

    fn split_chunk_media<'a>(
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

        if params.temperature <= 0.0 && !params.has_penalties() {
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
            apply_penalties(&mut logits, &generated, params);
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
        if params.temperature <= 0.0 && constrained.is_none() && !params.has_penalties() {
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
            apply_penalties(&mut logits, &generated, params);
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

            let has_penalties = params.has_penalties();
            let mut draft_history: Vec<u32> = if has_penalties {
                generated.clone()
            } else {
                Vec::new()
            };
            for step in 0..k_steps {
                let emb = self.language_model.embed_ids(&[d_tok]);
                let (next_d, h_next) = if params.temperature <= 0.0 && !has_penalties {
                    drafter.forward_greedy(&emb, &d_h, base_pos + step, &cache, &self.backend)
                } else {
                    let (mut d_logits, h_next) =
                        drafter.forward(&emb, &d_h, base_pos + step, 1, &cache, &self.backend);
                    if has_penalties {
                        apply_penalties(&mut d_logits, &draft_history, params);
                    }
                    if params.temperature <= 0.0 {
                        (argmax(&d_logits), h_next)
                    } else {
                        let probs = logits_to_probs(&mut d_logits, params);
                        let tok = sample_from_probs(&probs, &mut rng_state);
                        draft_probs.push(probs);
                        (tok, h_next)
                    }
                };
                if has_penalties {
                    draft_history.push(next_d);
                }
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

            if params.temperature <= 0.0 && !has_penalties {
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
                } else if let Backend::Metal(mt) = &self.backend {
                    let (inputs_embeds, token_ple, vis_opt) =
                        self.prepare_embeddings(&verify_ids, &[], &[])?;
                    match self.language_model.forward_metal_greedy_batch_with_hidden(
                        &inputs_embeds,
                        token_ple.as_deref(),
                        vis_opt.as_deref(),
                        verify_ids.len(),
                        &mut cache,
                        &self.lm_head,
                        mt,
                    ) {
                        Ok(pair) => pair,
                        Err(e) => {
                            eprintln!("[Metal fallback mtp_verify]: {e}");
                            let (all_logits, h_out) =
                                self.forward_with_hidden(&verify_ids, &[], &[], &mut cache, true)?;
                            let toks: Vec<u32> = (0..verify_ids.len())
                                .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                                .collect();
                            (toks, h_out)
                        }
                    }
                } else if let Backend::Vulkan(vk) = &self.backend {
                    let (inputs_embeds, token_ple, vis_opt) =
                        self.prepare_embeddings(&verify_ids, &[], &[])?;
                    match self.language_model.forward_vulkan_greedy_batch_with_hidden(
                        &inputs_embeds,
                        token_ple.as_deref(),
                        vis_opt.as_deref(),
                        verify_ids.len(),
                        &mut cache,
                        &self.lm_head,
                        vk,
                    ) {
                        Ok(pair) => pair,
                        Err(e) => {
                            eprintln!("[Vulkan fallback mtp_verify]: {e}");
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
                if params.temperature <= 0.0 {
                    for (j, &dt) in draft_tokens.iter().enumerate() {
                        let slot = &mut all_logits[j * vocab..(j + 1) * vocab];
                        apply_penalties(slot, &generated, params);
                        let t_tok = argmax(slot);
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
                        let slot = &mut all_logits[k_steps * vocab..(k_steps + 1) * vocab];
                        apply_penalties(slot, &generated, params);
                        next_tok = argmax(slot);
                    }
                } else {
                    for (j, &dt) in draft_tokens.iter().enumerate() {
                        let slot = &mut all_logits[j * vocab..(j + 1) * vocab];
                        apply_penalties(slot, &generated, params);
                        let p_t = logits_to_probs(slot, params);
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
                        let slot = &mut all_logits[k_steps * vocab..(k_steps + 1) * vocab];
                        apply_penalties(slot, &generated, params);
                        let p_bonus = logits_to_probs(slot, params);
                        next_tok = sample_from_probs(&p_bonus, &mut rng_state);
                    }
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

    /// Chunked text-only prefill helper for benchmarking (`pp<N>`), returning the greedy next token.
    pub fn bench_prefill(&self, input_ids: &[u32], cache: &mut KvCache) -> Result<u32> {
        if input_ids.is_empty() {
            return Ok(self.config.text_config.bos_token_id);
        }
        self.check_ctx_capacity(cache.seq_len, input_ids.len())?;
        const PREFILL_CHUNK: usize = 512;
        let mut offset = 0usize;
        while input_ids.len() - offset > PREFILL_CHUNK {
            self.prefill_hidden_only(&input_ids[offset..offset + PREFILL_CHUNK], &[], &[], cache)?;
            offset += PREFILL_CHUNK;
        }
        self.forward_greedy_next_token(&input_ids[offset..], &[], &[], cache)
    }

    /// Chunked text-only prefill returning `(greedy_next_token, last_post_norm_hidden)` for MTP benchmarks.
    pub fn bench_prefill_with_hidden(
        &self,
        input_ids: &[u32],
        cache: &mut KvCache,
    ) -> Result<(u32, Vec<f32>)> {
        if input_ids.is_empty() {
            return Ok((
                self.config.text_config.bos_token_id,
                vec![0.0f32; self.config.text_config.hidden_size],
            ));
        }
        self.check_ctx_capacity(cache.seq_len, input_ids.len())?;
        const PREFILL_CHUNK: usize = 512;
        let mut offset = 0usize;
        while input_ids.len() - offset > PREFILL_CHUNK {
            self.prefill_hidden_only(&input_ids[offset..offset + PREFILL_CHUNK], &[], &[], cache)?;
            offset += PREFILL_CHUNK;
        }
        let (logits, hidden) =
            self.forward_with_hidden(&input_ids[offset..], &[], &[], cache, false)?;
        Ok((argmax(&logits), hidden))
    }

    /// Run `num_tokens` greedy single-token decode steps (ignoring EOS) for `tg<N>` benchmarking.
    pub fn bench_decode_greedy(
        &self,
        start_token: u32,
        num_tokens: usize,
        cache: &mut KvCache,
    ) -> Result<usize> {
        let mut cur = start_token;
        let mut decoded = 0usize;
        while decoded < num_tokens && cache.seq_len < self.max_ctx_len {
            cur = self.forward_greedy_next_token(&[cur], &[], &[], cache)?;
            decoded += 1;
        }
        Ok(decoded)
    }

    /// Run greedy MTP speculative decoding for `num_tokens` tokens (ignoring EOS) for benchmarking.
    pub fn bench_decode_mtp(
        &self,
        start_token: u32,
        start_hidden: &[f32],
        num_tokens: usize,
        mtp_steps: usize,
        cache: &mut KvCache,
    ) -> Result<MtpBenchStats> {
        let drafter = self
            .mtp_drafter
            .as_ref()
            .ok_or_else(|| crate::error::Error::InvalidArg("no MTP drafter attached".into()))?;
        let hidden = self.config.text_config.hidden_size;
        let vocab = self.config.text_config.vocab_size;

        let mut cur_tok = start_token;
        let mut h_state = start_hidden.to_vec();
        let mut stats = MtpBenchStats::default();

        while stats.generated < num_tokens && cache.seq_len < self.max_ctx_len {
            let remaining = num_tokens - stats.generated;
            let ctx_rem = self.max_ctx_len.saturating_sub(cache.seq_len);
            let k_steps = mtp_steps.min(remaining).min(ctx_rem.saturating_sub(1));
            if k_steps == 0 {
                let _ = self.forward_greedy_next_token(&[cur_tok], &[], &[], cache)?;
                stats.generated += 1;
                break;
            }
            let base_pos = cache.seq_len;

            let mut draft_tokens = Vec::with_capacity(k_steps);
            let mut d_tok = cur_tok;
            let mut d_h = h_state.clone();
            for step in 0..k_steps {
                let emb = self.language_model.embed_ids(&[d_tok]);
                let (next_d, h_next) =
                    drafter.forward_greedy(&emb, &d_h, base_pos + step, cache, &self.backend);
                draft_tokens.push(next_d);
                d_tok = next_d;
                d_h = h_next;
            }
            stats.drafted += k_steps;
            stats.verify_steps += 1;

            let mut verify_ids = Vec::with_capacity(1 + k_steps);
            verify_ids.push(cur_tok);
            verify_ids.extend_from_slice(&draft_tokens);

            let (t_tokens, all_hidden) = if let Backend::Cuda(cu) = &self.backend {
                let (inputs_embeds, token_ple, vis_opt) =
                    self.prepare_embeddings(&verify_ids, &[], &[])?;
                match self.language_model.forward_cuda_greedy_batch_with_hidden(
                    &inputs_embeds,
                    token_ple.as_deref(),
                    vis_opt.as_deref(),
                    verify_ids.len(),
                    cache,
                    &self.lm_head,
                    cu,
                ) {
                    Ok(pair) => pair,
                    Err(_) => {
                        let (all_logits, h_out) =
                            self.forward_with_hidden(&verify_ids, &[], &[], cache, true)?;
                        let toks: Vec<u32> = (0..verify_ids.len())
                            .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                            .collect();
                        (toks, h_out)
                    }
                }
            } else if let Backend::Metal(mt) = &self.backend {
                let (inputs_embeds, token_ple, vis_opt) =
                    self.prepare_embeddings(&verify_ids, &[], &[])?;
                match self.language_model.forward_metal_greedy_batch_with_hidden(
                    &inputs_embeds,
                    token_ple.as_deref(),
                    vis_opt.as_deref(),
                    verify_ids.len(),
                    cache,
                    &self.lm_head,
                    mt,
                ) {
                    Ok(pair) => pair,
                    Err(_) => {
                        let (all_logits, h_out) =
                            self.forward_with_hidden(&verify_ids, &[], &[], cache, true)?;
                        let toks: Vec<u32> = (0..verify_ids.len())
                            .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                            .collect();
                        (toks, h_out)
                    }
                }
            } else if let Backend::Vulkan(vk) = &self.backend {
                let (inputs_embeds, token_ple, vis_opt) =
                    self.prepare_embeddings(&verify_ids, &[], &[])?;
                match self.language_model.forward_vulkan_greedy_batch_with_hidden(
                    &inputs_embeds,
                    token_ple.as_deref(),
                    vis_opt.as_deref(),
                    verify_ids.len(),
                    cache,
                    &self.lm_head,
                    vk,
                ) {
                    Ok(pair) => pair,
                    Err(_) => {
                        let (all_logits, h_out) =
                            self.forward_with_hidden(&verify_ids, &[], &[], cache, true)?;
                        let toks: Vec<u32> = (0..verify_ids.len())
                            .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                            .collect();
                        (toks, h_out)
                    }
                }
            } else {
                let (all_logits, h_out) =
                    self.forward_with_hidden(&verify_ids, &[], &[], cache, true)?;
                let toks: Vec<u32> = (0..verify_ids.len())
                    .map(|j| argmax(&all_logits[j * vocab..(j + 1) * vocab]))
                    .collect();
                (toks, h_out)
            };

            let mut accepted = 0usize;
            let mut next_tok = t_tokens[k_steps];
            for (j, &dt) in draft_tokens.iter().enumerate() {
                let t_tok = t_tokens[j];
                if t_tok == dt {
                    accepted += 1;
                    stats.generated += 1;
                    if stats.generated >= num_tokens {
                        break;
                    }
                } else {
                    next_tok = t_tok;
                    break;
                }
            }
            stats.accepted += accepted;
            if stats.generated < num_tokens {
                stats.generated += 1;
            }
            cache.truncate(base_pos + accepted + 1);
            h_state = all_hidden[accepted * hidden..(accepted + 1) * hidden].to_vec();
            cur_tok = next_tok;
        }
        Ok(stats)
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

/// Apply repetition, presence, and frequency penalties in-place to raw logits based on
/// previously generated tokens. No-op when all penalties are at their neutral defaults.
pub(super) fn apply_penalties(logits: &mut [f32], generated: &[u32], params: &SamplingParams) {
    if !params.has_penalties() || generated.is_empty() {
        return;
    }
    let mut counts: HashMap<u32, u32> = HashMap::with_capacity(generated.len().min(256));
    for &tok in generated {
        *counts.entry(tok).or_insert(0) += 1;
    }
    let use_rep = (params.repetition_penalty - 1.0).abs() > 1e-6 && params.repetition_penalty > 0.0;
    let rep = params.repetition_penalty;
    let pres = params.presence_penalty;
    let freq = params.frequency_penalty;

    for (tok, count) in counts {
        let idx = tok as usize;
        if idx >= logits.len() {
            continue;
        }
        let mut l = logits[idx];
        if use_rep {
            if l > 0.0 {
                l /= rep;
            } else {
                l *= rep;
            }
        }
        if pres != 0.0 || freq != 0.0 {
            l -= pres + freq * (count as f32);
        }
        logits[idx] = l;
    }
}

/// Filter post-softmax probabilities using `top_k`, `min_p`, and `top_p`, returning
/// `(token_id, prob)` pairs sorted descending. Always keeps at least 1 token.
fn filter_prob_pairs(probs: &[f32], params: &SamplingParams) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    if params.top_k > 0 && params.top_k < pairs.len() {
        let k = params.top_k;
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    if params.min_p > 0.0 && !pairs.is_empty() {
        let threshold = pairs[0].1 * params.min_p;
        let keep = pairs
            .iter()
            .take_while(|&&(_, p)| p >= threshold)
            .count()
            .max(1);
        pairs.truncate(keep);
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = pairs.len();
        for (i, &(_, p)) in pairs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        pairs.truncate(keep.max(1));
    }

    pairs
}

pub(super) fn logits_to_probs(logits: &mut [f32], params: &SamplingParams) -> Vec<f32> {
    let inv_t = 1.0 / params.temperature.max(1e-6);
    for v in logits.iter_mut() {
        *v *= inv_t;
    }
    softmax_inplace(logits);

    let need_top_k = params.top_k > 0 && params.top_k < logits.len();
    let need_min_p = params.min_p > 0.0;
    let need_top_p = params.top_p > 0.0 && params.top_p < 1.0;
    if !need_top_k && !need_min_p && !need_top_p {
        return logits.to_vec();
    }

    let pairs = filter_prob_pairs(logits, params);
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
        return argmax(logits);
    }

    let inv_t = 1.0 / params.temperature;
    for v in logits.iter_mut() {
        *v *= inv_t;
    }
    softmax_inplace(logits);

    let pairs = filter_prob_pairs(logits, params);
    let total: f32 = pairs.iter().map(|(_, p)| *p).sum();

    let r = rand_f32(rng);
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

    #[test]
    fn min_p_filters_relative_to_top_probability_and_keeps_top_token() {
        // Softmax([0.0, -1.0, -3.0, -6.0]) ≈ [0.697, 0.256, 0.035, 0.002]
        // With min_p = 0.2, cutoff ≈ 0.139 => keeps indices 0 and 1, zeroes 2 and 3.
        let mut logits = vec![0.0f32, -1.0, -3.0, -6.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.2,
            ..SamplingParams::default()
        };
        let probs = logits_to_probs(&mut logits, &params);
        assert!(probs[0] > 0.7);
        assert!(probs[1] > 0.2);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Even with min_p = 1.0, at least the top-1 token is always retained.
        let mut logits2 = vec![0.0f32, -1.0, -3.0];
        let params_strict = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 1.0,
            ..SamplingParams::default()
        };
        let probs2 = logits_to_probs(&mut logits2, &params_strict);
        assert!((probs2[0] - 1.0).abs() < 1e-6);
        assert_eq!(probs2[1], 0.0);
        assert_eq!(probs2[2], 0.0);
    }

    #[test]
    fn repetition_presence_and_frequency_penalties_adjust_logits_accurately() {
        let default = SamplingParams::default();
        assert!(!default.has_penalties());

        // Repetition penalty: positive logits divided, negative logits multiplied.
        let mut logits = vec![4.0f32, -2.0, 3.0];
        let rep_params = SamplingParams {
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        };
        assert!(rep_params.has_penalties());
        apply_penalties(&mut logits, &[0, 1, 0], &rep_params);
        assert!((logits[0] - 2.0).abs() < 1e-6);
        assert!((logits[1] - (-4.0)).abs() < 1e-6);
        assert!((logits[2] - 3.0).abs() < 1e-6);

        // Presence + frequency penalties: tok 0 seen 3×, tok 1 seen 1×, tok 2 unseen.
        let mut logits2 = vec![10.0f32, 10.0, 10.0];
        let pf_params = SamplingParams {
            presence_penalty: 0.5,
            frequency_penalty: 1.25,
            ..SamplingParams::default()
        };
        assert!(pf_params.has_penalties());
        apply_penalties(&mut logits2, &[0, 1, 0, 0], &pf_params);
        // tok 0: 10 - (0.5 + 3 * 1.25) = 5.75
        // tok 1: 10 - (0.5 + 1 * 1.25) = 8.25
        // tok 2: unchanged = 10.0
        assert!((logits2[0] - 5.75).abs() < 1e-6);
        assert!((logits2[1] - 8.25).abs() < 1e-6);
        assert!((logits2[2] - 10.0).abs() < 1e-6);
    }
}
