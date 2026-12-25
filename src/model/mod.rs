pub mod audio;
pub mod config;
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
use crate::model::text::{Gemma4TextModel, KvCache};
use crate::model::vision::{Gemma4VisionModel, MultimodalEmbedder};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0, // greedy by default
            top_p: 0.95,
            top_k: 40,
            seed: 42,
        }
    }
}

/// Top-level Gemma 4 Conditional Generation model (Text + Vision + Audio + LM Head).
pub struct Gemma4Model {
    pub config: Gemma4Config,
    pub language_model: Gemma4TextModel,
    pub vision_tower: Option<Gemma4VisionModel>,
    pub embed_vision: Option<MultimodalEmbedder>,
    pub audio_tower: Option<Gemma4AudioModel>,
    pub embed_audio: Option<MultimodalEmbedder>,
    pub lm_head: WeightMatrix,
    /// Declared last so all resident GPU weight buffers are dropped before the Vulkan device.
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

        // Support both Gemma4ForConditionalGeneration (`model.language_model.*`) and
        // standalone Gemma4ForCausalLM (`model.*`).
        let text_prefix = if st.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let language_model =
            Gemma4TextModel::load(&st, text_prefix, config.text_config.clone(), &backend)?;

        let (vision_tower, embed_vision) = if let Some(vc) = &config.vision_config {
            if st.contains("model.vision_tower.patch_embedder.input_proj.weight") {
                let vt = Gemma4VisionModel::load(&st, "model.vision_tower", vc.clone(), &backend)?;
                let ev =
                    MultimodalEmbedder::load(&st, "model.embed_vision", vc.rms_norm_eps, &backend)?;
                (Some(vt), Some(ev))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let (audio_tower, embed_audio) = if let Some(ac) = &config.audio_config {
            if st.contains("model.audio_tower.output_proj.weight") {
                let at = Gemma4AudioModel::load(&st, "model.audio_tower", ac.clone(), &backend)?;
                let ea =
                    MultimodalEmbedder::load(&st, "model.embed_audio", ac.rms_norm_eps, &backend)?;
                (Some(at), Some(ea))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let lm_head = if st.contains("lm_head.weight") {
            let (s, w) = st.load_f32("lm_head.weight")?;
            WeightMatrix::new(s[0], s[1], w, &backend)?
        } else if config.tie_word_embeddings {
            WeightMatrix::new(
                config.text_config.vocab_size,
                config.text_config.hidden_size,
                language_model.embed_tokens.to_f32_vec(),
                &backend,
            )?
        } else {
            return Err(Error::Model("missing lm_head.weight".into()));
        };

        Ok(Self {
            config,
            backend,
            language_model,
            vision_tower,
            embed_vision,
            audio_tower,
            embed_audio,
            lm_head,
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
            let (info, raw) = gguf.tensor_raw("token_embd.weight")?;
            WeightMatrix::from_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                raw.to_vec(),
                &backend,
            )?
        };

        Ok(Self {
            config,
            language_model,
            vision_tower,
            embed_vision,
            audio_tower,
            embed_audio,
            lm_head,
            backend,
        })
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(&self.config.text_config)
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

        let has_vis_blocks = cur_vis_block >= 0;
        let hidden_out = self.language_model.forward(
            &inputs_embeds,
            token_ple.as_deref(),
            if has_vis_blocks {
                Some(&vision_block_ids)
            } else {
                None
            },
            seq_len,
            cache,
            &self.backend,
        );

        let mut logits = if all_logits {
            self.backend
                .linear(&hidden_out, &self.lm_head, None, seq_len)
        } else {
            let last = &hidden_out[(seq_len - 1) * hidden..seq_len * hidden];
            self.backend.linear(last, &self.lm_head, None, 1)
        };

        if let Some(cap) = self.config.text_config.final_logit_softcapping {
            for v in &mut logits {
                *v = (*v / cap).tanh() * cap;
            }
        }

        Ok(logits)
    }

    /// Generate tokens autoregressively, invoking `on_token(token_id)` for each generated token.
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
        let mut cache = self.new_cache();
        let mut rng_state = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut generated = Vec::new();

        if prompt_ids.is_empty() {
            return Ok(generated);
        }

        // Prefill
        let mut logits = self.forward(prompt_ids, images, audios, &mut cache, false)?;

        for _ in 0..params.max_new_tokens {
            let next_id = sample_token(&mut logits, params, &mut rng_state);
            if self.config.eos_token_ids.contains(&next_id) {
                break;
            }
            generated.push(next_id);
            on_token(next_id);

            // Decode next single token using KV cache
            logits = self.forward(&[next_id], &[], &[], &mut cache, false)?;
        }

        Ok(generated)
    }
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
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && params.top_k < pairs.len() {
        pairs.truncate(params.top_k);
    }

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
