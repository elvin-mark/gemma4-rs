pub mod audio;
pub mod config;
pub mod constrained;
mod generate;
pub mod mtp;
mod multimodal;
pub mod text;
pub mod vision;

pub use generate::{MtpBenchStats, SamplingParams};
pub use multimodal::{
    align_prefix_to_media_boundary, expand_multimodal_tokens, extract_audio_for_config,
    hash_processed_audio, hash_processed_image, multimodal_cache_keys, multimodal_common_prefix,
    preprocess_image_for_config,
};

use std::path::Path;

use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::formats::safetensors::SafeTensors;
use crate::media::{ProcessedAudio, ProcessedImage};
use crate::model::audio::Gemma4AudioModel;
use crate::model::config::{Gemma4AudioConfig, Gemma4Config};
use crate::model::mtp::Gemma4MtpDrafter;
use crate::model::text::{Gemma4TextModel, KvCache, KvCacheType, KvSnapshot};
use crate::model::vision::{Gemma4UnifiedVisionEmbedder, Gemma4VisionModel, MultimodalEmbedder};

/// Options controlling model loading, such as hybrid CPU MoE expert offloading.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelLoadOptions {
    /// Number of leading decoder layers whose MoE expert tensors (`gate_up_exps`,
    /// `down_exps`) stay in host RAM and execute on CPU while attention, dense MLP,
    /// router, KV cache, and `lm_head` stay on GPU (`CUDA` / `Vulkan`).
    /// `0` keeps all MoE experts on GPU; `usize::MAX` offloads all MoE layers (`--cpu-moe`).
    pub n_cpu_moe: usize,
    /// Optional CPU worker thread count used for hybrid CPU-side ops (such as CPU-offloaded
    /// MoE experts when running on a GPU backend). `None` defaults to physical cores.
    pub cpu_threads: Option<usize>,
}

/// Top-level Gemma 4 Conditional Generation model (Text + Vision + Audio + LM Head + optional MTP).
pub struct Gemma4Model {
    pub config: Gemma4Config,
    pub language_model: Gemma4TextModel,
    pub vision_tower: Option<Gemma4VisionModel>,
    pub unified_vision: Option<Gemma4UnifiedVisionEmbedder>,
    pub embed_vision: Option<MultimodalEmbedder>,
    pub audio_tower: Option<Gemma4AudioModel>,
    pub embed_audio: Option<MultimodalEmbedder>,
    pub lm_head: WeightMatrix,
    pub mtp_drafter: Option<Gemma4MtpDrafter>,
    /// Effective maximum context length (`<= config.text_config.max_position_embeddings`), configurable via `--ctx-size`.
    pub max_ctx_len: usize,
    /// KV cache storage precision (`F16` default, `Q8_0` optional, `F32` CPU-only), configurable via `--kv-type`.
    pub kv_type: KvCacheType,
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
        Self::load_with_options(
            model_path,
            mmproj_path,
            backend,
            ModelLoadOptions::default(),
        )
    }

    pub fn load_with_options(
        model_path: &Path,
        mmproj_path: Option<&Path>,
        backend: Backend,
        options: ModelLoadOptions,
    ) -> Result<Self> {
        if model_path.is_file()
            && model_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        {
            return Self::load_gguf_with_options(model_path, mmproj_path, backend, options);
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

        let language_model = Gemma4TextModel::load_with_options(
            &st,
            text_prefix,
            config.text_config.clone(),
            &backend,
            options.n_cpu_moe,
            options.cpu_threads,
        )?;

        let (vision_tower, unified_vision, embed_vision) = if let Some(vc) = &config.vision_config {
            if st.contains("model.vision_embedder.patch_dense.weight") {
                let uv = Gemma4UnifiedVisionEmbedder::load(
                    &st,
                    "model.vision_embedder",
                    vc.clone(),
                    &backend,
                )?;
                let ev =
                    MultimodalEmbedder::load(&st, "model.embed_vision", vc.rms_norm_eps, &backend)?;
                (None, Some(uv), Some(ev))
            } else if st.contains("vision_embedder.patch_dense.weight") {
                let uv = Gemma4UnifiedVisionEmbedder::load(
                    &st,
                    "vision_embedder",
                    vc.clone(),
                    &backend,
                )?;
                let ev = MultimodalEmbedder::load(&st, "embed_vision", vc.rms_norm_eps, &backend)?;
                (None, Some(uv), Some(ev))
            } else if st.contains("model.embed_vision.patch_dense.weight") {
                let uv = Gemma4UnifiedVisionEmbedder::load(
                    &st,
                    "model.embed_vision",
                    vc.clone(),
                    &backend,
                )?;
                let ev = MultimodalEmbedder::load(
                    &st,
                    "model.embed_vision.multimodal_embedder",
                    vc.rms_norm_eps,
                    &backend,
                )?;
                (None, Some(uv), Some(ev))
            } else if st.contains("embed_vision.patch_dense.weight") {
                let uv =
                    Gemma4UnifiedVisionEmbedder::load(&st, "embed_vision", vc.clone(), &backend)?;
                let ev = MultimodalEmbedder::load(
                    &st,
                    "embed_vision.multimodal_embedder",
                    vc.rms_norm_eps,
                    &backend,
                )?;
                (None, Some(uv), Some(ev))
            } else {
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
                    (Some(vt), None, Some(ev))
                } else {
                    (None, None, None)
                }
            }
        } else {
            (None, None, None)
        };

        let (audio_tower, embed_audio) = if let Some(ac) = &config.audio_config {
            let (at_prefix, ea_prefix) = if st.contains("model.audio_tower.output_proj.weight") {
                (Some("model.audio_tower"), Some("model.embed_audio"))
            } else if st.contains("audio_tower.output_proj.weight") {
                (Some("audio_tower"), Some("embed_audio"))
            } else if ac.is_unified && st.contains("model.embed_audio.embedding_projection.weight")
            {
                (None, Some("model.embed_audio"))
            } else if ac.is_unified && st.contains("embed_audio.embedding_projection.weight") {
                (None, Some("embed_audio"))
            } else {
                (None, None)
            };
            match (at_prefix, ea_prefix) {
                (Some(atp), Some(eap)) => {
                    let at = Gemma4AudioModel::load(&st, atp, ac.clone(), &backend)?;
                    let ea = MultimodalEmbedder::load(&st, eap, ac.rms_norm_eps, &backend)?;
                    (Some(at), Some(ea))
                }
                (None, Some(eap)) => {
                    let ea = MultimodalEmbedder::load(&st, eap, ac.rms_norm_eps, &backend)?;
                    (None, Some(ea))
                }
                _ => (None, None),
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
            unified_vision,
            embed_vision,
            audio_tower,
            embed_audio,
            lm_head,
            mtp_drafter: None,
            max_ctx_len,
            kv_type: KvCacheType::default(),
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
        Self::load_gguf_with_options(gguf_path, mmproj_path, backend, ModelLoadOptions::default())
    }

    pub fn load_gguf_with_options(
        gguf_path: &Path,
        mmproj_path: Option<&Path>,
        backend: Backend,
        options: ModelLoadOptions,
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

        let language_model = Gemma4TextModel::load_gguf_with_options(
            &gguf,
            config.text_config.clone(),
            &backend,
            options.n_cpu_moe,
            options.cpu_threads,
        )?;

        let (vision_tower, unified_vision, embed_vision, audio_tower, embed_audio) =
            if let Some(mp_path) = mmproj_path {
                let mp = GgufFile::open(mp_path)?;
                let is_unified_vision = mp
                    .get_meta("clip.vision.projector_type")
                    .and_then(|v| v.as_str())
                    == Some("gemma4uv")
                    || mp.contains("v.patch_norm.1.weight");
                let (vt, uv, ev) = if is_unified_vision && mp.contains("v.patch_embd.weight") {
                    let uv = Gemma4UnifiedVisionEmbedder::load_gguf(&mp, &backend)?;
                    let eps = uv.config.rms_norm_eps;
                    config.vision_config = Some(uv.config.clone());
                    let ev = MultimodalEmbedder::load_gguf(
                        &mp,
                        "mm.input_projection.weight",
                        eps,
                        &backend,
                    )?;
                    (None, Some(uv), Some(ev))
                } else if mp.contains("v.patch_embd.weight") {
                    let vt = Gemma4VisionModel::load_gguf(&mp, &backend)?;
                    let eps = vt.config.rms_norm_eps;
                    config.vision_config = Some(vt.config.clone());
                    let ev = MultimodalEmbedder::load_gguf(
                        &mp,
                        "mm.input_projection.weight",
                        eps,
                        &backend,
                    )?;
                    (Some(vt), None, Some(ev))
                } else {
                    (None, None, None)
                };

                let is_unified_audio = mp
                    .get_meta("clip.audio.projector_type")
                    .and_then(|v| v.as_str())
                    == Some("gemma4ua")
                    || (mp.contains("mm.a.input_projection.weight")
                        && !mp.contains("a.input_projection.weight"));
                let (at, ea) = if is_unified_audio && mp.contains("mm.a.input_projection.weight") {
                    let eps = mp
                        .get_meta("clip.audio.attention.layer_norm_epsilon")
                        .and_then(|v| v.as_f32())
                        .unwrap_or(1e-6);
                    let ea = MultimodalEmbedder::load_gguf(
                        &mp,
                        "mm.a.input_projection.weight",
                        eps,
                        &backend,
                    )?;
                    let audio_dim = ea.proj.in_features;
                    config.audio_config = Some(Gemma4AudioConfig {
                        hidden_size: audio_dim,
                        num_hidden_layers: 0,
                        num_attention_heads: 0,
                        hidden_act: "silu".to_string(),
                        subsampling_conv_channels: [audio_dim, 0],
                        conv_kernel_size: 0,
                        residual_weight: 0.5,
                        attention_chunk_size: 0,
                        attention_context_left: 0,
                        attention_context_right: 0,
                        attention_logit_cap: 0.0,
                        attention_invalid_logits_value: -1.0e9,
                        use_clipped_linears: false,
                        rms_norm_eps: eps,
                        gradient_clipping: 1.0e10,
                        output_proj_dims: audio_dim,
                        is_unified: true,
                        audio_samples_per_token: audio_dim,
                    });
                    (None, Some(ea))
                } else if mp.contains("a.input_projection.weight") {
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
                (vt, uv, ev, at, ea)
            } else {
                (None, None, None, None, None)
            };

        let lm_head = if gguf.contains("output.weight") {
            let (info, raw) = gguf.tensor_shared("output.weight")?;
            WeightMatrix::from_shared_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                raw,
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
            unified_vision,
            embed_vision,
            audio_tower,
            embed_audio,
            lm_head,
            mtp_drafter: None,
            max_ctx_len,
            kv_type: KvCacheType::default(),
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

    pub fn set_kv_type(&mut self, kv_type: KvCacheType) {
        self.kv_type = kv_type;
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new_with_type(&self.config.text_config, self.kv_type)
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
            &[
                u8::from(matches!(self.backend, Backend::Cuda(_))),
                self.kv_type.to_u8(),
            ],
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
        let ev = self
            .embed_vision
            .as_ref()
            .ok_or_else(|| Error::Model("model has no embed_vision".into()))?;

        let (vis_feats, num_tokens) = if let Some(uv) = &self.unified_vision {
            uv.forward(
                &image.pixel_values,
                &image.image_position_ids,
                image.max_patches,
                &self.backend,
            )
        } else if let Some(vt) = &self.vision_tower {
            vt.forward(
                &image.pixel_values,
                &image.image_position_ids,
                image.max_patches,
                &self.backend,
            )
        } else {
            return Err(Error::Model("model has no vision tower".into()));
        };
        let projected = ev.forward(&vis_feats, num_tokens, &self.backend);
        // Release oversized vision-only GPU scratch (> 32 MB) immediately after encoding.
        self.backend.trim_scratch(32 * 1024 * 1024);
        Ok((projected, num_tokens))
    }

    /// Encode audio features into language-model embedding space `[num_soft_tokens, text_hidden_size]`.
    pub fn encode_audio(&self, audio: &ProcessedAudio) -> Result<(Vec<f32>, usize)> {
        let ea = self
            .embed_audio
            .as_ref()
            .ok_or_else(|| Error::Model("model has no embed_audio".into()))?;

        let (aud_feats, num_tokens) = if let Some(at) = &self.audio_tower {
            at.forward(
                &audio.input_features,
                &audio.input_features_mask,
                audio.num_frames,
                audio.num_mel_bins,
                &self.backend,
            )
        } else if self
            .config
            .audio_config
            .as_ref()
            .is_some_and(|ac| ac.is_unified)
        {
            // Encoder-free unified audio: strip padding frames and project raw waveform frames directly.
            let dim = audio.num_mel_bins;
            let mut valid_feats = Vec::with_capacity(audio.input_features.len());
            let mut num_valid = 0usize;
            for (t, &is_valid) in audio.input_features_mask.iter().enumerate() {
                if is_valid {
                    valid_feats.extend_from_slice(&audio.input_features[t * dim..(t + 1) * dim]);
                    num_valid += 1;
                }
            }
            (valid_feats, num_valid)
        } else {
            return Err(Error::Model("model has no audio tower".into()));
        };
        let projected = ea.forward(&aud_feats, num_tokens, &self.backend);
        // Release oversized audio-only GPU scratch (> 32 MB) immediately after encoding.
        self.backend.trim_scratch(32 * 1024 * 1024);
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
        if seq_len == 0 {
            return Err(Error::Model("input_ids must not be empty".into()));
        }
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
        if let Backend::Metal(mt) = &self.backend {
            match self.language_model.forward_metal_with_lm_head(
                &inputs_embeds,
                token_ple.as_deref(),
                vis_opt.as_deref(),
                seq_len,
                cache,
                &self.lm_head,
                self.config.text_config.final_logit_softcapping,
                all_logits,
                mt,
            ) {
                Ok(pair) => return Ok(pair),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[Metal fallback forward_with_hidden]: {e}");
                }
            }
        }
        if let Backend::Vulkan(vk) = &self.backend {
            match self.language_model.forward_vulkan_with_lm_head(
                &inputs_embeds,
                token_ple.as_deref(),
                vis_opt.as_deref(),
                seq_len,
                cache,
                &self.lm_head,
                self.config.text_config.final_logit_softcapping,
                all_logits,
                vk,
            ) {
                Ok(pair) => return Ok(pair),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[Vulkan fallback forward_with_hidden]: {e}");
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
        )?;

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
        if seq_len == 0 {
            return Err(Error::Model("input_ids must not be empty".into()));
        }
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
        if let Backend::Metal(mt) = &self.backend {
            match self.language_model.forward_metal_greedy(
                &inputs_embeds,
                token_ple.as_deref(),
                vis_opt.as_deref(),
                seq_len,
                cache,
                &self.lm_head,
                self.config.text_config.final_logit_softcapping,
                mt,
            ) {
                Ok(tok) => return Ok(tok),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[Metal fallback forward_greedy]: {e}");
                }
            }
        }
        if let Backend::Vulkan(vk) = &self.backend {
            match self.language_model.forward_vulkan_greedy(
                &inputs_embeds,
                token_ple.as_deref(),
                vis_opt.as_deref(),
                seq_len,
                cache,
                &self.lm_head,
                self.config.text_config.final_logit_softcapping,
                vk,
            ) {
                Ok(tok) => return Ok(tok),
                Err(e) => {
                    if cache.seq_len > 0 {
                        return Err(e);
                    }
                    eprintln!("[Vulkan fallback forward_greedy]: {e}");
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
        )?;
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
}

#[cfg(test)]
mod tests {
    use super::generate::logits_to_probs;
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
