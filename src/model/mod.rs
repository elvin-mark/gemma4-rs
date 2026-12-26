pub mod audio;
pub mod config;
pub mod constrained;
pub mod mtp;
pub mod text;
pub mod vision;

use std::path::Path;

use crate::backend::cpu::softmax_inplace;
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::formats::safetensors::SafeTensors;
use crate::media::{ProcessedAudio, ProcessedImage};
use crate::model::audio::Gemma4AudioModel;
use crate::model::config::Gemma4Config;
use crate::model::constrained::ConstrainedDecoder;
use crate::model::mtp::Gemma4MtpDrafter;
use crate::model::text::{Gemma4TextModel, KvCache, KvSnapshot};
use crate::model::vision::{Gemma4VisionModel, MultimodalEmbedder};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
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
            seed: 42,
            mtp_steps: 4,
        }
    }
}

/// Top-level Gemma 4 Conditional Generation model (Text + Vision + Audio + LM Head + optional MTP).
pub struct Gemma4Model {
    pub config: Gemma4Config,
    pub language_model: Gemma4TextModel,
    pub vision_tower: Option<Gemma4VisionModel>,
    pub embed_vision: Option<MultimodalEmbedder>,
    pub audio_tower: Option<Gemma4AudioModel>,
    pub embed_audio: Option<MultimodalEmbedder>,
    pub lm_head: WeightMatrix,
    pub mtp_drafter: Option<Gemma4MtpDrafter>,
    /// Effective maximum context length (`<= config.text_config.max_position_embeddings`), configurable via `--ctx-size`.
    pub max_ctx_len: usize,
    /// Declared last so all resident GPU weight buffers are dropped before the Vulkan/CUDA device.
    pub backend: Backend,
}

impl Gemma4Model {
    pub fn load(model_path: &Path, backend: Backend) -> Result<Self> {
        Self::load_with_mmproj(model_path, None, backend)
    }

    pub fn load_with_mmproj(
        model_path: &Path,
        mmproj_path: Option<&Path>,
        backend: Backend,
    ) -> Result<Self> {
        if model_path.is_file()
            && model_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        {
            return Self::load_gguf_with_mmproj(model_path, mmproj_path, backend);
        }

        let config = Gemma4Config::from_dir(model_path)?;
        let st = SafeTensors::load_dir(model_path)?;

        // Support Gemma4ForConditionalGeneration (`model.language_model.*`),
        // EmbeddingGemma2Model (`language_model.*`), and standalone CausalLM (`model.*`).
        let text_prefix = if st.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if st.contains("language_model.embed_tokens.weight") {
            "language_model"
        } else {
            "model"
        };

        let language_model =
            Gemma4TextModel::load(&st, text_prefix, config.text_config.clone(), &backend)?;

        let (vision_tower, embed_vision) = if let Some(vc) = &config.vision_config {
            let (vt_prefix, ev_prefix) =
                if st.contains("model.vision_tower.patch_embedder.input_proj.weight") {
                    (Some("model.vision_tower"), Some("model.embed_vision"))
                } else if st.contains("vision_tower.patch_embedder.input_proj.weight") {
                    (Some("vision_tower"), Some("embed_vision"))
                } else {
                    (None, None)
                };
            if let (Some(vtp), Some(evp)) = (vt_prefix, ev_prefix) {
                let vt = Gemma4VisionModel::load(&st, vtp, vc.clone(), &backend)?;
                let ev = MultimodalEmbedder::load(&st, evp, vc.rms_norm_eps, &backend)?;
                (Some(vt), Some(ev))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let (audio_tower, embed_audio) = if let Some(ac) = &config.audio_config {
            let (at_prefix, ea_prefix) = if st.contains("model.audio_tower.output_proj.weight") {
                (Some("model.audio_tower"), Some("model.embed_audio"))
            } else if st.contains("audio_tower.output_proj.weight") {
                (Some("audio_tower"), Some("embed_audio"))
            } else {
                (None, None)
            };
            if let (Some(atp), Some(eap)) = (at_prefix, ea_prefix) {
                let at = Gemma4AudioModel::load(&st, atp, ac.clone(), &backend)?;
                let ea = MultimodalEmbedder::load(&st, eap, ac.rms_norm_eps, &backend)?;
                (Some(at), Some(ea))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let emb_proj_key = format!("{text_prefix}.embedding_projection.weight");
        let lm_head = if st.contains(&emb_proj_key) {
            let (s, w) = st.load_f32(&emb_proj_key)?;
            WeightMatrix::new(s[0], s[1], w, &backend)?
        } else if st.contains("lm_head.weight") {
            let (s, w) = st.load_f32("lm_head.weight")?;
            WeightMatrix::new(s[0], s[1], w, &backend)?
        } else if config.tie_word_embeddings {
            language_model.embed_tokens.to_shared_weight_matrix(
                config.text_config.vocab_size,
                config.text_config.hidden_size,
                &backend,
            )?
        } else {
            return Err(Error::Model(
                "missing lm_head.weight / embedding_projection.weight".into(),
            ));
        };

        let max_ctx_len = config.text_config.max_position_embeddings;
        Ok(Self {
            config,
            backend,
            language_model,
            vision_tower,
            embed_vision,
            audio_tower,
            embed_audio,
            lm_head,
            mtp_drafter: None,
            max_ctx_len,
        })
    }

    pub fn load_gguf(gguf_path: &Path, backend: Backend) -> Result<Self> {
        Self::load_gguf_with_mmproj(gguf_path, None, backend)
    }

    pub fn load_gguf_with_mmproj(
        gguf_path: &Path,
        mmproj_path: Option<&Path>,
        backend: Backend,
    ) -> Result<Self> {
        let gguf = GgufFile::open(gguf_path)?;
        let mut config = Gemma4Config::from_gguf(&gguf)?;

        // Resolve multimodal token IDs from the embedded GGUF vocabulary if present
        if let Some(tokens) = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
        {
            for (idx, val) in tokens.iter().enumerate() {
                match val.as_str() {
                    Some("<|image>") | Some("<|boi|>") | Some("<start_of_image>") => {
                        config.boi_token_id = idx as u32
                    }
                    Some("<image|>") | Some("<|eoi|>") | Some("<end_of_image>") => {
                        config.eoi_token_id = idx as u32
                    }
                    Some("<|image|>") | Some("<image_soft_token>") => {
                        config.image_token_id = idx as u32
                    }
                    Some("<|video|>") | Some("<video_soft_token>") => {
                        config.video_token_id = idx as u32
                    }
                    Some("<|audio>") | Some("<|boa|>") | Some("<start_of_audio>") => {
                        config.boa_token_id = idx as u32
                    }
                    Some("<audio|>") | Some("<|eoa|>") | Some("<end_of_audio>") => {
                        config.eoa_token_id = idx as u32
                    }
                    Some("<|audio|>") | Some("<audio_soft_token>") => {
                        config.audio_token_id = idx as u32
                    }
                    Some("<turn|>") | Some("<end_of_turn>") => {
                        let id = idx as u32;
                        if !config.eos_token_ids.contains(&id) {
                            config.eos_token_ids.push(id);
                        }
                        if !config.text_config.eos_token_ids.contains(&id) {
                            config.text_config.eos_token_ids.push(id);
                        }
                    }
                    _ => {}
                }
            }
        }

        let language_model =
            Gemma4TextModel::load_gguf(&gguf, config.text_config.clone(), &backend)?;

        let (vision_tower, embed_vision, audio_tower, embed_audio) =
            if let Some(mp_path) = mmproj_path {
                let mp = GgufFile::open(mp_path)?;
                let (vt, ev) = if mp.contains("v.patch_embd.weight") {
                    let vt = Gemma4VisionModel::load_gguf(&mp, &backend)?;
                    let eps = vt.config.rms_norm_eps;
                    config.vision_config = Some(vt.config.clone());
                    let ev = MultimodalEmbedder::load_gguf(
                        &mp,
                        "mm.input_projection.weight",
                        eps,
                        &backend,
                    )?;
                    (Some(vt), Some(ev))
                } else {
                    (None, None)
                };

                let (at, ea) = if mp.contains("a.input_projection.weight") {
                    let at = Gemma4AudioModel::load_gguf(&mp, &backend)?;
                    let eps = at.config.rms_norm_eps;
                    config.audio_config = Some(at.config.clone());
                    let ea = MultimodalEmbedder::load_gguf(
                        &mp,
                        "mm.a.input_projection.weight",
                        eps,
                        &backend,
                    )?;
                    (Some(at), Some(ea))
                } else {
                    (None, None)
                };
                (vt, ev, at, ea)
            } else {
                (None, None, None, None)
            };

        let lm_head = if gguf.contains("output.weight") {
            let (info, raw) = gguf.tensor_raw("output.weight")?;
            WeightMatrix::from_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                raw.to_vec(),
                &backend,
            )?
        } else {
            let (info, _) = gguf.tensor_raw("token_embd.weight")?;
            language_model.embed_tokens.to_shared_weight_matrix(
                info.dims[1],
                info.dims[0],
                &backend,
            )?
        };

        let max_ctx_len = config.text_config.max_position_embeddings;
        Ok(Self {
            config,
            language_model,
            vision_tower,
            embed_vision,
            audio_tower,
            embed_audio,
            lm_head,
            mtp_drafter: None,
            max_ctx_len,
            backend,
        })
    }

    /// Set the effective maximum context length (`1..=config.text_config.max_position_embeddings`).
    pub fn set_ctx_size(&mut self, ctx_size: usize) -> Result<()> {
        if ctx_size == 0 {
            return Err(Error::InvalidArg("--ctx-size must be > 0".into()));
        }
        let model_max = self.config.text_config.max_position_embeddings;
        if ctx_size > model_max {
            return Err(Error::InvalidArg(format!(
                "--ctx-size {ctx_size} exceeds model max_position_embeddings ({model_max})"
            )));
        }
        self.max_ctx_len = ctx_size;
        Ok(())
    }

    fn check_ctx_capacity(&self, past_len: usize, add_len: usize) -> Result<()> {
        if past_len.saturating_add(add_len) > self.max_ctx_len {
            return Err(Error::InvalidArg(format!(
                "context length {} exceeds limit {} (configure with --ctx-size, model max {})",
                past_len.saturating_add(add_len),
                self.max_ctx_len,
                self.config.text_config.max_position_embeddings
            )));
        }
        Ok(())
    }

    /// Attach a `gemma4-assistant` MTP speculative drafter GGUF to this model.
    pub fn attach_mtp(&mut self, mtp_path: &Path) -> Result<()> {
        let drafter =
            Gemma4MtpDrafter::load_gguf(mtp_path, &self.config.text_config, &self.backend)?;
        self.mtp_drafter = Some(drafter);
        Ok(())
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(&self.config.text_config)
    }

    /// Deterministic 64-bit model & KV-layout fingerprint (FNV-1a) used to validate `KvSnapshot`s.
    pub fn kv_cache_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let tc = &self.config.text_config;
        mix(&mut h, &(tc.num_hidden_layers as u64).to_le_bytes());
        mix(&mut h, &(tc.hidden_size as u64).to_le_bytes());
        mix(&mut h, &(tc.vocab_size as u64).to_le_bytes());
        mix(&mut h, &(tc.sliding_window as u64).to_le_bytes());
        mix(&mut h, &(tc.num_kv_shared_layers as u64).to_le_bytes());
        mix(&mut h, &(tc.head_dim as u64).to_le_bytes());
        mix(&mut h, &(tc.global_head_dim as u64).to_le_bytes());
        mix(&mut h, &(tc.num_attention_heads as u64).to_le_bytes());
        mix(&mut h, &(tc.num_key_value_heads as u64).to_le_bytes());
        mix(
            &mut h,
            &(tc.num_global_key_value_heads.unwrap_or(0) as u64).to_le_bytes(),
        );
        for lt in &tc.layer_types {
            mix(&mut h, lt.as_bytes());
            mix(&mut h, &[0xff]);
        }
        mix(
            &mut h,
            &[u8::from(matches!(self.backend, Backend::Cuda(_)))],
        );
        // Mix a tiny sample of actual token embedding weights to distinguish quantizations/fine-tunes
        let sample_ids: [u32; 3] = [
            0,
            1.min(tc.vocab_size.saturating_sub(1)) as u32,
            2.min(tc.vocab_size.saturating_sub(1)) as u32,
        ];
        let sample_emb = self.language_model.embed_ids(&sample_ids);
        for &v in sample_emb.iter().take(64) {
            mix(&mut h, &v.to_bits().to_le_bytes());
        }
        h
    }

    /// Capture a host-RAM `KvSnapshot` from `cache` + `tokens`.
    pub fn capture_kv_snapshot(&self, cache: &KvCache, tokens: &[u32]) -> Result<KvSnapshot> {
        KvSnapshot::capture(cache, tokens, self.kv_cache_fingerprint(), &self.backend)
    }

    /// Restore `snap` into `cache`, returning its cached token prefix.
    pub fn restore_kv_snapshot(&self, snap: &KvSnapshot, cache: &mut KvCache) -> Result<Vec<u32>> {
        snap.restore_into(cache, self.kv_cache_fingerprint(), &self.backend)?;
        Ok(snap.tokens.clone())
    }

    /// Save `cache` + `tokens` to `path` on disk.
    pub fn save_kv_cache(&self, path: &Path, cache: &KvCache, tokens: &[u32]) -> Result<()> {
        let snap = self.capture_kv_snapshot(cache, tokens)?;
        snap.save_to_file(path)
    }

    /// Load a `KvSnapshot` from `path` on disk and restore it into `cache`, returning its `tokens`.
    pub fn load_kv_cache(&self, path: &Path, cache: &mut KvCache) -> Result<Vec<u32>> {
        let snap = KvSnapshot::load_from_file(path, self.kv_cache_fingerprint())?;
        self.restore_kv_snapshot(&snap, cache)
    }

    /// Encode an image into language-model embedding space `[num_soft_tokens, text_hidden_size]`.
    pub fn encode_image(&self, image: &ProcessedImage) -> Result<(Vec<f32>, usize)> {
        let vt = self
            .vision_tower
            .as_ref()
            .ok_or_else(|| Error::Model("model has no vision tower".into()))?;
        let ev = self
            .embed_vision
            .as_ref()
            .ok_or_else(|| Error::Model("model has no embed_vision".into()))?;

        let (vis_feats, num_tokens) = vt.forward(
            &image.pixel_values,
            &image.image_position_ids,
            image.max_patches,
            &self.backend,
        );
        let projected = ev.forward(&vis_feats, num_tokens, &self.backend);
        Ok((projected, num_tokens))
    }

    /// Encode audio features into language-model embedding space `[num_soft_tokens, text_hidden_size]`.
    pub fn encode_audio(&self, audio: &ProcessedAudio) -> Result<(Vec<f32>, usize)> {
        let at = self
            .audio_tower
            .as_ref()
            .ok_or_else(|| Error::Model("model has no audio tower".into()))?;
        let ea = self
            .embed_audio
            .as_ref()
            .ok_or_else(|| Error::Model("model has no embed_audio".into()))?;

        let (aud_feats, num_tokens) = at.forward(
            &audio.input_features,
            &audio.input_features_mask,
            audio.num_frames,
            audio.num_mel_bins,
            &self.backend,
        );
        let projected = ea.forward(&aud_feats, num_tokens, &self.backend);
        Ok((projected, num_tokens))
    }

    /// Run a forward pass over `input_ids` with optional images and audio.
    ///
    /// If `all_logits` is true, returns logits for all `seq_len` positions (`[seq_len, vocab_size]`).
    /// Otherwise returns logits for only the last position (`[vocab_size]`).
    pub fn forward(
        &self,
        input_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        cache: &mut KvCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let (logits, _) = self.forward_with_hidden(input_ids, images, audios, cache, all_logits)?;
        Ok(logits)
    }

    /// Prepare token embeddings, optional PLE token embeddings, and optional vision block IDs.
    #[allow(clippy::type_complexity)]
    fn prepare_embeddings(
        &self,
        input_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>, Option<Vec<i32>>)> {
        let seq_len = input_ids.len();
        let hidden = self.config.text_config.hidden_size;
        let pad_id = self.config.text_config.pad_token_id;
        let img_id = self.config.image_token_id;
        let vid_id = self.config.video_token_id;
        let aud_id = self.config.audio_token_id;

        // Replace multimodal placeholder IDs with pad_token_id for text/PLE embedding lookups
        let mut llm_input_ids = Vec::with_capacity(seq_len);
        let mut vision_block_ids = vec![-1i32; seq_len];
        let mut cur_vis_block = -1i32;
        let mut prev_is_vis = false;

        for (i, &id) in input_ids.iter().enumerate() {
            let is_vis = id == img_id || id == vid_id;
            let is_mm = is_vis || id == aud_id;
            llm_input_ids.push(if is_mm { pad_id } else { id });
            if is_vis {
                if !prev_is_vis {
                    cur_vis_block += 1;
                }
                vision_block_ids[i] = cur_vis_block;
            }
            prev_is_vis = is_vis;
        }

        let mut inputs_embeds = self.language_model.embed_ids(&llm_input_ids);
        let token_ple = self.language_model.get_per_layer_inputs(&llm_input_ids);

        // Scatter image embeddings into image_token_id positions
        if !images.is_empty() {
            let mut all_img_feats = Vec::new();
            let mut total_img_tokens = 0usize;
            for img in images {
                let (feats, n) = self.encode_image(img)?;
                all_img_feats.extend_from_slice(&feats);
                total_img_tokens += n;
            }
            let mut feat_idx = 0usize;
            for (pos, &id) in input_ids.iter().enumerate() {
                if id == img_id {
                    if feat_idx >= total_img_tokens {
                        return Err(Error::Model(format!(
                            "more image_token_id placeholders than encoded image tokens ({total_img_tokens})"
                        )));
                    }
                    let src = &all_img_feats[feat_idx * hidden..(feat_idx + 1) * hidden];
                    inputs_embeds[pos * hidden..(pos + 1) * hidden].copy_from_slice(src);
                    feat_idx += 1;
                }
            }
            if feat_idx != total_img_tokens {
                return Err(Error::Model(format!(
                    "image token count mismatch: placeholders={feat_idx}, features={total_img_tokens}"
                )));
            }
        }

        // Scatter audio embeddings into audio_token_id positions
        if !audios.is_empty() {
            let mut all_aud_feats = Vec::new();
            let mut total_aud_tokens = 0usize;
            for aud in audios {
                let (feats, n) = self.encode_audio(aud)?;
                all_aud_feats.extend_from_slice(&feats);
                total_aud_tokens += n;
            }
            let mut feat_idx = 0usize;
            for (pos, &id) in input_ids.iter().enumerate() {
                if id == aud_id {
                    if feat_idx >= total_aud_tokens {
                        return Err(Error::Model(format!(
                            "more audio_token_id placeholders than encoded audio tokens ({total_aud_tokens})"
                        )));
                    }
                    let src = &all_aud_feats[feat_idx * hidden..(feat_idx + 1) * hidden];
                    inputs_embeds[pos * hidden..(pos + 1) * hidden].copy_from_slice(src);
                    feat_idx += 1;
                }
            }
            if feat_idx != total_aud_tokens {
                return Err(Error::Model(format!(
                    "audio token count mismatch: placeholders={feat_idx}, features={total_aud_tokens}"
                )));
            }
        }

        let vis_opt = if cur_vis_block >= 0 {
            Some(vision_block_ids)
        } else {
            None
        };
        Ok((inputs_embeds, token_ple, vis_opt))
    }

    /// Run a forward pass and return `(logits, post_final_norm_hidden)`.
    ///
    /// When `all_logits` is true, returns `logits` `[seq_len, vocab]` and `hidden` `[seq_len, hidden]`.
    /// Otherwise returns only the last position's `logits` `[vocab]` and `hidden` `[hidden]`.
    pub fn forward_with_hidden(
        &self,
        input_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        cache: &mut KvCache,
        all_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let seq_len = input_ids.len();
        self.check_ctx_capacity(cache.seq_len, seq_len)?;
        let hidden = self.config.text_config.hidden_size;
        let (inputs_embeds, token_ple, vis_opt) =
            self.prepare_embeddings(input_ids, images, audios)?;

        if let Backend::Cuda(cu) = &self.backend {
            match self.language_model.forward_cuda_with_lm_head(
                &inputs_embeds,
                token_ple.as_deref(),
                vis_opt.as_deref(),
                seq_len,
                cache,
                &self.lm_head,
                self.config.text_config.final_logit_softcapping,
                all_logits,
                cu,
            ) {
                Ok(pair) => return Ok(pair),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[CUDA fallback forward_with_hidden]: {e}");
                }
            }
        }

        let hidden_out = self.language_model.forward(
            &inputs_embeds,
            token_ple.as_deref(),
            vis_opt.as_deref(),
            seq_len,
            cache,
            &self.backend,
        );

        let (mut logits, h_ret) = if all_logits {
            let l = self
                .backend
                .linear(&hidden_out, &self.lm_head, None, seq_len);
            (l, hidden_out)
        } else {
            let last = &hidden_out[(seq_len - 1) * hidden..seq_len * hidden];
            let l = self.backend.linear(last, &self.lm_head, None, 1);
            (l, last.to_vec())
        };

        if let Some(cap) = self.config.text_config.final_logit_softcapping {
            for v in &mut logits {
                *v = (*v / cap).tanh() * cap;
            }
        }

        Ok((logits, h_ret))
    }

    /// Greedy next-token fast path: on CUDA runs the entire decoder + `lm_head` + `softcap`
    /// + two-stage `argmax` in VRAM, transferring only 4 bytes (`u32`) back to the host.
    pub fn forward_greedy_next_token(
        &self,
        input_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        cache: &mut KvCache,
    ) -> Result<u32> {
        let seq_len = input_ids.len();
        self.check_ctx_capacity(cache.seq_len, seq_len)?;
        let (inputs_embeds, token_ple, vis_opt) =
            self.prepare_embeddings(input_ids, images, audios)?;
        if let Backend::Cuda(cu) = &self.backend {
            match self.language_model.forward_cuda_greedy(
                &inputs_embeds,
                token_ple.as_deref(),
                vis_opt.as_deref(),
                seq_len,
                cache,
                &self.lm_head,
                self.config.text_config.final_logit_softcapping,
                cu,
            ) {
                Ok(tok) => return Ok(tok),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[CUDA fallback forward_greedy]: {e}");
                }
            }
        }
        let hidden = self.config.text_config.hidden_size;
        let hidden_out = self.language_model.forward(
            &inputs_embeds,
            token_ple.as_deref(),
            vis_opt.as_deref(),
            seq_len,
            cache,
            &self.backend,
        );
        let last = &hidden_out[(seq_len - 1) * hidden..seq_len * hidden];
        // `tanh(x / cap) * cap` is strictly monotonic for cap > 0, so argmax is identical without softcap.
        Ok(self.backend.argmax_linear(last, &self.lm_head))
    }

    /// True when this model is a bidirectional embedding model (e.g. `google/embeddinggemma-2`).
    pub fn is_embedding_model(&self) -> bool {
        self.config.text_config.embedding_dim.is_some()
    }

    /// Output embedding dimensionality (`768` for EmbeddingGemma 2, or `hidden_size` for causal models).
    pub fn embedding_dim(&self) -> usize {
        self.config
            .text_config
            .embedding_dim
            .unwrap_or(self.config.text_config.hidden_size)
    }

    /// Compute per-token projected embeddings `[seq_len, embedding_dim]`.
    /// For `EmbeddingGemma2Model`, this matches `model(...).last_hidden_state` 1:1.
    pub fn embed_token_states(
        &self,
        input_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
    ) -> Result<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(Error::InvalidArg(
                "cannot embed empty token sequence".into(),
            ));
        }
        let mut cache = self.new_cache();
        if self.is_embedding_model() {
            // `lm_head` holds `embedding_projection.weight` (`[embedding_dim, hidden_size]`)
            // and `final_logit_softcapping` is `None`.
            self.forward(input_ids, images, audios, &mut cache, true)
        } else {
            // Fallback for causal Gemma 4 models: use post-final-norm hidden states.
            let (_, hidden) =
                self.forward_with_hidden(input_ids, images, audios, &mut cache, true)?;
            Ok(hidden)
        }
    }

    /// Compute a single pooled embedding vector for `input_ids` (plus optional images/audio).
    ///
    /// Performs mean pooling across non-pad tokens, optional Matryoshka truncation to
    /// `dimensions` (e.g. `512`, `256`, `128`), and optional L2 normalization.
    pub fn embed(
        &self,
        input_ids: &[u32],
        images: &[ProcessedImage],
        audios: &[ProcessedAudio],
        dimensions: Option<usize>,
        normalize: bool,
    ) -> Result<Vec<f32>> {
        let full_dim = self.embedding_dim();
        let target_dim = match dimensions {
            Some(d) => {
                if d == 0 || d > full_dim {
                    return Err(Error::InvalidArg(format!(
                        "requested embedding dimensions {d} out of range 1..={full_dim}"
                    )));
                }
                d
            }
            None => full_dim,
        };

        let token_states = self.embed_token_states(input_ids, images, audios)?;
        let seq_len = input_ids.len();
        let pad_id = self.config.text_config.pad_token_id;

        let mut pooled = vec![0.0f32; target_dim];
        let mut count = 0usize;
        for (t, &id) in input_ids.iter().enumerate() {
            if id == pad_id {
                continue;
            }
            let row = &token_states[t * full_dim..t * full_dim + target_dim];
            for d in 0..target_dim {
                pooled[d] += row[d];
            }
            count += 1;
        }
        if count == 0 {
            // If every token happened to be pad_id, fall back to mean over all positions.
            for t in 0..seq_len {
                let row = &token_states[t * full_dim..t * full_dim + target_dim];
                for d in 0..target_dim {
                    pooled[d] += row[d];
                }
            }
            count = seq_len.max(1);
        }
        let inv = 1.0 / (count as f32);
        for v in &mut pooled {
            *v *= inv;
        }

        if normalize {
            let norm_sq: f64 = pooled.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let norm = norm_sq.sqrt().max(1e-12);
            for v in &mut pooled {
                *v = (*v as f64 / norm) as f32;
            }
        }

        Ok(pooled)
    }

    /// Generate tokens autoregressively, invoking `on_token(token_id)` for each generated token.
    /// Automatically uses lossless MTP speculative decoding when an MTP drafter is attached.
    /// Run hidden-state prefill only (no `lm_head` projection) for an intermediate chunk.
    fn prefill_hidden_only(&self, chunk: &[u32], cache: &mut KvCache) -> Result<()> {
        let (emb, ple, vis) = self.prepare_embeddings(chunk, &[], &[])?;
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
            );
        }
        Ok(())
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
        if images.is_empty() && audios.is_empty() && prompt_ids.len() > PREFILL_CHUNK {
            while prompt_ids.len() - prefill_start > PREFILL_CHUNK {
                let chunk = &prompt_ids[prefill_start..prefill_start + PREFILL_CHUNK];
                self.prefill_hidden_only(chunk, &mut cache)?;
                prefill_start += PREFILL_CHUNK;
            }
        }
        let tail_prompt = &prompt_ids[prefill_start..];

        if params.temperature <= 0.0 {
            let mut next_id =
                self.forward_greedy_next_token(tail_prompt, images, audios, &mut cache)?;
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
        let mut logits = self.forward(tail_prompt, images, audios, &mut cache, false)?;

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
        self.check_ctx_capacity(0, prompt_ids.len())?;

        // Reuse the shared KV prefix for both pure-text and multimodal prompts (via content-hashed
        // media cache keys) whenever sliding-window ring buffers remain intact.
        let cache_keys = multimodal_cache_keys(prompt_ids, &self.config, images, audios);
        let (prefill_slice, prefill_keys, rem_images, rem_audios) =
            if cache.seq_len == cached_tokens.len() {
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

        // Chunk long text-only suffix prefills into 512-token slices to bound CUDA activation scratch VRAM
        const PREFILL_CHUNK: usize = 512;
        let (final_prefill, final_prefill_keys) =
            if rem_images.is_empty() && rem_audios.is_empty() && prefill_slice.len() > PREFILL_CHUNK
            {
                let mut offset = 0usize;
                while prefill_slice.len() - offset > PREFILL_CHUNK {
                    let chunk = &prefill_slice[offset..offset + PREFILL_CHUNK];
                    let chunk_keys = &prefill_keys[offset..offset + PREFILL_CHUNK];
                    self.prefill_hidden_only(chunk, cache)?;
                    cached_tokens.extend_from_slice(chunk_keys);
                    offset += PREFILL_CHUNK;
                }
                (&prefill_slice[offset..], &prefill_keys[offset..])
            } else {
                (prefill_slice, prefill_keys)
            };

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
                self.prefill_hidden_only(chunk, &mut cache)?;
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

fn logits_to_probs(logits: &mut [f32], params: &SamplingParams) -> Vec<f32> {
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

/// Insert multimodal placeholder token sequences (`boi + image_token*N + eoi`, `boa + audio_token*M + eoa`)
/// into a token sequence. If no placeholder tokens are already in `ids`, prepends them right after BOS.
pub fn expand_multimodal_tokens(
    ids: &[u32],
    config: &Gemma4Config,
    images: &[ProcessedImage],
    audios: &[ProcessedAudio],
) -> Vec<u32> {
    let has_img_ph = ids.contains(&config.image_token_id);
    let has_aud_ph = ids.contains(&config.audio_token_id);

    let mut out = Vec::with_capacity(ids.len() + 64);
    let mut img_idx = 0usize;
    let mut aud_idx = 0usize;

    let mut inserted_prefix_media = false;

    for (pos, &id) in ids.iter().enumerate() {
        if id == config.image_token_id && img_idx < images.len() {
            out.push(config.boi_token_id);
            for _ in 0..images[img_idx].num_soft_tokens {
                out.push(config.image_token_id);
            }
            out.push(config.eoi_token_id);
            img_idx += 1;
        } else if id == config.audio_token_id && aud_idx < audios.len() {
            out.push(config.boa_token_id);
            for _ in 0..audios[aud_idx].num_soft_tokens {
                out.push(config.audio_token_id);
            }
            out.push(config.eoa_token_id);
            aud_idx += 1;
        } else {
            out.push(id);
            if pos == 0 && id == config.text_config.bos_token_id && !inserted_prefix_media {
                inserted_prefix_media = true;
                if !has_img_ph {
                    for img in images {
                        out.push(config.boi_token_id);
                        for _ in 0..img.num_soft_tokens {
                            out.push(config.image_token_id);
                        }
                        out.push(config.eoi_token_id);
                    }
                    img_idx = images.len();
                }
                if !has_aud_ph {
                    for aud in audios {
                        out.push(config.boa_token_id);
                        for _ in 0..aud.num_soft_tokens {
                            out.push(config.audio_token_id);
                        }
                        out.push(config.eoa_token_id);
                    }
                    aud_idx = audios.len();
                }
            }
        }
    }

    // If there was no BOS token and media wasn't inserted yet, prepend at start
    if !inserted_prefix_media
        && (!has_img_ph && !images.is_empty() || !has_aud_ph && !audios.is_empty())
    {
        let mut prefix = Vec::new();
        if !has_img_ph {
            for img in images {
                prefix.push(config.boi_token_id);
                for _ in 0..img.num_soft_tokens {
                    prefix.push(config.image_token_id);
                }
                prefix.push(config.eoi_token_id);
            }
        }
        if !has_aud_ph {
            for aud in audios {
                prefix.push(config.boa_token_id);
                for _ in 0..aud.num_soft_tokens {
                    prefix.push(config.audio_token_id);
                }
                prefix.push(config.eoa_token_id);
            }
        }
        prefix.extend(out);
        return prefix;
    }

    out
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

/// Compute a deterministic 64-bit FNV-1a content hash for a `ProcessedImage`.
pub fn hash_processed_image(img: &ProcessedImage) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(img.max_patches as u64).to_le_bytes());
    mix(&(img.patch_dim as u64).to_le_bytes());
    mix(&(img.num_soft_tokens as u64).to_le_bytes());
    for &p in &img.image_position_ids {
        mix(&p.to_le_bytes());
    }
    for &v in &img.pixel_values {
        mix(&v.to_bits().to_le_bytes());
    }
    h
}

/// Compute a deterministic 64-bit FNV-1a content hash for a `ProcessedAudio`.
pub fn hash_processed_audio(aud: &ProcessedAudio) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(aud.num_frames as u64).to_le_bytes());
    mix(&(aud.num_mel_bins as u64).to_le_bytes());
    mix(&(aud.num_soft_tokens as u64).to_le_bytes());
    for &m in &aud.input_features_mask {
        mix(&[u8::from(m)]);
    }
    for &v in &aud.input_features {
        mix(&v.to_bits().to_le_bytes());
    }
    h
}

#[inline]
fn media_token_key(tag_bits: u32, content_hash: u64, offset: usize) -> u32 {
    let payload = match offset {
        0 => (content_hash as u32) & 0x3FFF_FFFF,
        1 => ((content_hash >> 30) as u32) & 0x3FFF_FFFF,
        _ => {
            let mut x = content_hash ^ ((offset as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            x ^= x >> 33;
            x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            x ^= x >> 33;
            (x as u32) & 0x3FFF_FFFF
        }
    };
    tag_bits | payload
}

/// Build content-addressed KV prefix cache keys for `input_ids` with optional images and audio.
///
/// Text tokens keep their exact `u32` vocab ID (`< 0x8000_0000`). Image and audio soft-token
/// placeholders are replaced with high-bit-tagged hashes (`0x8000_0000` / `0xC000_0000`) derived
/// from the actual image/audio content so two different images/audios of the same length never
/// collide in the KV cache, while identical media across turns achieves 100% prefix reuse.
pub fn multimodal_cache_keys(
    input_ids: &[u32],
    config: &Gemma4Config,
    images: &[ProcessedImage],
    audios: &[ProcessedAudio],
) -> Vec<u32> {
    if images.is_empty() && audios.is_empty() {
        return input_ids.to_vec();
    }
    let img_hashes: Vec<u64> = images.iter().map(hash_processed_image).collect();
    let aud_hashes: Vec<u64> = audios.iter().map(hash_processed_audio).collect();
    let img_id = config.image_token_id;
    let vid_id = config.video_token_id;
    let aud_id = config.audio_token_id;

    let mut keys = Vec::with_capacity(input_ids.len());
    let mut img_idx = 0usize;
    let mut img_tok_off = 0usize;
    let mut aud_idx = 0usize;
    let mut aud_tok_off = 0usize;

    for &id in input_ids {
        if (id == img_id || id == vid_id) && img_idx < images.len() {
            keys.push(media_token_key(
                0x8000_0000,
                img_hashes[img_idx],
                img_tok_off,
            ));
            img_tok_off += 1;
            if img_tok_off >= images[img_idx].num_soft_tokens {
                img_idx += 1;
                img_tok_off = 0;
            }
        } else if id == aud_id && aud_idx < audios.len() {
            keys.push(media_token_key(
                0xC000_0000,
                aud_hashes[aud_idx],
                aud_tok_off,
            ));
            aud_tok_off += 1;
            if aud_tok_off >= audios[aud_idx].num_soft_tokens {
                aud_idx += 1;
                aud_tok_off = 0;
            }
        } else {
            keys.push(id);
        }
    }
    keys
}

/// Align a common prefix length `common` so it never splits inside a single image or audio block.
pub fn align_prefix_to_media_boundary(
    prompt_ids: &[u32],
    mut common: usize,
    config: &Gemma4Config,
) -> usize {
    let is_mm = |id: u32| {
        id == config.image_token_id || id == config.video_token_id || id == config.audio_token_id
    };
    if common > 0 && common < prompt_ids.len() && is_mm(prompt_ids[common]) {
        while common > 0 && is_mm(prompt_ids[common - 1]) {
            common -= 1;
        }
        if common > 0
            && (prompt_ids[common - 1] == config.boi_token_id
                || prompt_ids[common - 1] == config.boa_token_id)
        {
            common -= 1;
        }
    }
    common
}

/// Compute the reusable common prefix length and how many complete images/audios lie within it.
pub fn multimodal_common_prefix(
    prompt_ids: &[u32],
    cache_keys: &[u32],
    cached_tokens: &[u32],
    config: &Gemma4Config,
    images: &[ProcessedImage],
    audios: &[ProcessedAudio],
) -> (usize, usize, usize) {
    let raw_common = cache_keys
        .iter()
        .zip(cached_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(prompt_ids.len().saturating_sub(1));
    let common = align_prefix_to_media_boundary(prompt_ids, raw_common, config);

    let mut skip_imgs = 0usize;
    let mut img_tok_off = 0usize;
    let mut skip_auds = 0usize;
    let mut aud_tok_off = 0usize;
    for &id in &prompt_ids[..common] {
        if (id == config.image_token_id || id == config.video_token_id) && skip_imgs < images.len()
        {
            img_tok_off += 1;
            if img_tok_off >= images[skip_imgs].num_soft_tokens {
                skip_imgs += 1;
                img_tok_off = 0;
            }
        } else if id == config.audio_token_id && skip_auds < audios.len() {
            aud_tok_off += 1;
            if aud_tok_off >= audios[skip_auds].num_soft_tokens {
                skip_auds += 1;
                aud_tok_off = 0;
            }
        }
    }
    (common, skip_imgs, skip_auds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multimodal_cache_keys_distinguish_different_images_and_reuse_identical_ones() {
        let mut cfg = Gemma4Config::from_json_str("{}").unwrap();
        cfg.boi_token_id = 10;
        cfg.image_token_id = 11;
        cfg.eoi_token_id = 12;

        let make_img = |val: f32| ProcessedImage {
            pixel_values: vec![val; 16],
            image_position_ids: vec![0, 0, 1, 0],
            max_patches: 2,
            patch_dim: 8,
            num_soft_tokens: 3,
        };
        let img_a = make_img(0.25);
        let img_b = make_img(0.75);

        let turn1 = vec![2, 10, 11, 11, 11, 12, 100, 101];
        let turn2 = vec![2, 10, 11, 11, 11, 12, 100, 101, 200, 201];

        let keys_t1_a = multimodal_cache_keys(&turn1, &cfg, std::slice::from_ref(&img_a), &[]);
        let keys_t2_a = multimodal_cache_keys(&turn2, &cfg, std::slice::from_ref(&img_a), &[]);
        let keys_t2_b = multimodal_cache_keys(&turn2, &cfg, &[img_b], &[]);

        // Same image on turn 2 reuses all 8 tokens of turn 1 and skips 1 image
        let (common_a, skip_imgs_a, skip_auds_a) = multimodal_common_prefix(
            &turn2,
            &keys_t2_a,
            &keys_t1_a,
            &cfg,
            std::slice::from_ref(&img_a),
            &[],
        );
        assert_eq!(common_a, 8);
        assert_eq!(skip_imgs_a, 1);
        assert_eq!(skip_auds_a, 0);

        // Different image on turn 2 only reuses [BOS, BOI] (aligned before image block) and skips 0 images
        let (common_b, skip_imgs_b, _) = multimodal_common_prefix(
            &turn2,
            &keys_t2_b,
            &keys_t1_a,
            &cfg,
            std::slice::from_ref(&img_a),
            &[],
        );
        assert_eq!(common_b, 1);
        assert_eq!(skip_imgs_b, 0);
    }

    #[test]
    fn logits_to_probs_applies_top_k_and_top_p_filtering() {
        let mut logits = vec![10.0f32, 9.0, 1.0, 0.0, -5.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 0.99,
            ..SamplingParams::default()
        };
        let probs = logits_to_probs(&mut logits, &params);
        assert!(probs[0] > 0.0 && probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        assert_eq!(probs[4], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}
