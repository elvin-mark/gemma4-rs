use std::path::Path;

use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::formats::json::JsonValue;

#[derive(Debug, Clone)]
pub struct RopeParams {
    pub rope_type: String,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub factor: f64,
}

#[derive(Debug, Clone)]
pub struct DiffusionConfig {
    pub canvas_length: usize,
    pub max_denoising_steps: usize,
    pub t_min: f32,
    pub t_max: f32,
    pub entropy_bound: f32,
    pub stability_threshold: usize,
    pub confidence_threshold: f32,
}

impl Default for DiffusionConfig {
    fn default() -> Self {
        Self {
            canvas_length: 256,
            max_denoising_steps: 48,
            t_min: 0.4,
            t_max: 0.8,
            entropy_bound: 0.1,
            stability_threshold: 1,
            confidence_threshold: 0.005,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub hidden_activation: String,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub final_logit_softcapping: Option<f32>,
    pub use_bidirectional_attention: Option<String>,
    pub vocab_size_per_layer_input: usize,
    pub hidden_size_per_layer_input: usize,
    pub attention_k_eq_v: bool,
    pub num_kv_shared_layers: usize,
    pub enable_moe_block: bool,
    pub use_double_wide_mlp: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
    pub sliding_rope: RopeParams,
    pub full_rope: RopeParams,
    /// True for encoder-only bidirectional models (e.g. `google/embeddinggemma-2`).
    pub is_bidirectional_encoder: bool,
    /// Output embedding dimension for embedding models (`None` for causal LMs).
    pub embedding_dim: Option<usize>,
    /// Block-diffusion configuration for DiffusionGemma models (`None` for autoregressive LMs).
    pub diffusion: Option<DiffusionConfig>,
}

impl Gemma4TextConfig {
    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if self.layer_types[layer_idx] == "full_attention" {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    pub fn layer_num_kv_heads(&self, layer_idx: usize) -> usize {
        if self.layer_types[layer_idx] == "full_attention"
            && (self.attention_k_eq_v || self.is_bidirectional_encoder)
        {
            self.num_global_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    pub fn first_kv_shared_layer_idx(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    pub fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        self.num_kv_shared_layers > 0 && layer_idx >= self.first_kv_shared_layer_idx()
    }

    pub fn is_diffusion(&self) -> bool {
        self.diffusion.is_some()
    }
}

#[derive(Debug, Clone)]
pub struct Gemma4VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_activation: String,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub pooling_kernel_size: usize,
    pub patch_size: usize,
    pub position_embedding_size: usize,
    pub use_clipped_linears: bool,
    pub standardize: bool,
    pub default_output_length: usize,
}

#[derive(Debug, Clone)]
pub struct Gemma4AudioConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub hidden_act: String,
    pub subsampling_conv_channels: [usize; 2],
    pub conv_kernel_size: usize,
    pub residual_weight: f32,
    pub attention_chunk_size: usize,
    pub attention_context_left: usize,
    pub attention_context_right: usize,
    pub attention_logit_cap: f32,
    pub attention_invalid_logits_value: f32,
    pub use_clipped_linears: bool,
    pub rms_norm_eps: f32,
    pub gradient_clipping: f32,
    pub output_proj_dims: usize,
}

#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub text_config: Gemma4TextConfig,
    pub vision_config: Option<Gemma4VisionConfig>,
    pub audio_config: Option<Gemma4AudioConfig>,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub boa_token_id: u32,
    pub eoa_token_id: u32,
    pub audio_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Gemma4Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)?;
        let mut cfg = Self::from_json_str(&text)?;
        let gen_path = dir.join("generation_config.json");
        if gen_path.is_file() {
            if let Ok(gen_text) = std::fs::read_to_string(&gen_path) {
                if let Ok(gen_root) = JsonValue::parse(&gen_text) {
                    cfg.apply_generation_config(&gen_root);
                }
            }
        }
        Ok(cfg)
    }

    fn apply_generation_config(&mut self, gen_root: &JsonValue) {
        let gen_eos = parse_eos_ids(gen_root.get("eos_token_id"));
        for id in gen_eos {
            if !self.eos_token_ids.contains(&id) {
                self.eos_token_ids.push(id);
            }
            if !self.text_config.eos_token_ids.contains(&id) {
                self.text_config.eos_token_ids.push(id);
            }
        }
        if let Some(diff) = &mut self.text_config.diffusion {
            if let Some(steps) = gen_root
                .get("max_denoising_steps")
                .and_then(|v| v.as_usize())
                .filter(|&s| s > 0)
            {
                diff.max_denoising_steps = steps;
            }
            if let Some(v) = gen_root.get("t_min").and_then(|v| v.as_f64()) {
                diff.t_min = v as f32;
            }
            if let Some(v) = gen_root.get("t_max").and_then(|v| v.as_f64()) {
                diff.t_max = v as f32;
            }
            if let Some(v) = gen_root
                .get("sampler_config")
                .and_then(|s| s.get("entropy_bound"))
                .and_then(|v| v.as_f64())
            {
                diff.entropy_bound = v as f32;
            }
            if let Some(v) = gen_root
                .get("stability_threshold")
                .and_then(|v| v.as_usize())
            {
                diff.stability_threshold = v;
            }
            if let Some(v) = gen_root
                .get("confidence_threshold")
                .and_then(|v| v.as_f64())
            {
                diff.confidence_threshold = v as f32;
            }
        }
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("gemma4");
        if arch != "gemma4" && arch != "gemma-embedding2" && arch != "diffusion-gemma" {
            return Err(Error::Config(format!(
                "GGUF architecture '{arch}' is not 'gemma4', 'gemma-embedding2', or 'diffusion-gemma'"
            )));
        }
        let is_embedding2 = arch == "gemma-embedding2";
        let is_diffusion = arch == "diffusion-gemma";

        let k = |suffix: &str| format!("{arch}.{suffix}");
        let meta_usize = |suffix: &str, default: usize| -> usize {
            gguf.get_meta(&k(suffix))
                .and_then(|v| v.as_usize())
                .unwrap_or(default)
        };
        let meta_f32 = |suffix: &str, default: f32| -> f32 {
            gguf.get_meta(&k(suffix))
                .and_then(|v| v.as_f32())
                .unwrap_or(default)
        };

        let num_hidden_layers = meta_usize("block_count", 30);
        let hidden_size = meta_usize("embedding_length", 1536);

        // `feed_forward_length` can be a scalar or per-layer array (for double-wide MLP).
        let (intermediate_size, use_double_wide_mlp) =
            match gguf.get_meta(&k("feed_forward_length")) {
                Some(v) if v.as_array().is_some() => {
                    let arr = v.as_array().unwrap();
                    let first = arr.first().and_then(|x| x.as_usize()).unwrap_or(6144);
                    let last = arr.last().and_then(|x| x.as_usize()).unwrap_or(first);
                    (first, last == first * 2)
                }
                Some(v) => (v.as_usize().unwrap_or(6144), false),
                None => (6144, false),
            };

        let num_attention_heads = meta_usize("attention.head_count", 8);

        // `attention.head_count_kv` can be a scalar or per-layer array (e.g. 26B-A4B has 8 for SWA, 2 for full).
        let layer_types: Vec<String> = match gguf
            .get_meta(&k("attention.sliding_window_pattern"))
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr
                .iter()
                .map(|v| {
                    if v.as_bool().unwrap_or(false) {
                        "sliding_attention".to_string()
                    } else {
                        "full_attention".to_string()
                    }
                })
                .collect(),
            None => (0..num_hidden_layers)
                .map(|i| {
                    if i + 1 == num_hidden_layers || (i + 1) % 6 == 0 {
                        "full_attention".to_string()
                    } else {
                        "sliding_attention".to_string()
                    }
                })
                .collect(),
        };

        let (num_key_value_heads, num_global_key_value_heads) =
            match gguf.get_meta(&k("attention.head_count_kv")) {
                Some(v) if v.as_array().is_some() => {
                    let arr = v.as_array().unwrap();
                    let mut swa_kv = None;
                    let mut full_kv = None;
                    for (idx, ltype) in layer_types.iter().enumerate() {
                        if let Some(val) = arr.get(idx).and_then(|x| x.as_usize()) {
                            if ltype == "sliding_attention" && swa_kv.is_none() {
                                swa_kv = Some(val);
                            } else if ltype == "full_attention" && full_kv.is_none() {
                                full_kv = Some(val);
                            }
                        }
                    }
                    let swa = swa_kv.or(full_kv).unwrap_or(1);
                    let global = full_kv.filter(|&g| g != swa);
                    (swa, global)
                }
                Some(v) => (v.as_usize().unwrap_or(1), None),
                None => (1, None),
            };

        let global_head_dim = meta_usize("attention.key_length", 512);
        let head_dim = meta_usize("attention.key_length_swa", global_head_dim);
        let num_kv_shared_layers = meta_usize("attention.shared_kv_layers", 0);
        // llama.cpp stores `2 * hf_sliding_window` for bidirectional EmbeddingGemma 2.
        let raw_sliding_window = meta_usize("attention.sliding_window", 512);
        let sliding_window = if is_embedding2 {
            raw_sliding_window / 2
        } else {
            raw_sliding_window
        };
        let rms_norm_eps = meta_f32("attention.layer_norm_rms_epsilon", 1e-6);
        let hidden_size_per_layer_input = meta_usize("embedding_length_per_layer_input", 0);
        let final_logit_softcapping = if is_embedding2 {
            None
        } else {
            gguf.get_meta(&k("final_logit_softcapping"))
                .and_then(|v| v.as_f32())
                .filter(|&c| c > 0.0)
        };
        let embedding_dim = if is_embedding2 {
            let dim = gguf
                .get_meta(&k("embedding_length_out"))
                .and_then(|v| v.as_usize())
                .or_else(|| {
                    gguf.tensors
                        .get("output.weight")
                        .and_then(|t| t.dims.get(1).copied())
                })
                .unwrap_or(768);
            Some(dim)
        } else {
            None
        };

        let num_experts = meta_usize("expert_count", 0);
        let top_k_experts = meta_usize("expert_used_count", 0);
        let moe_intermediate_size = match gguf.get_meta(&k("expert_feed_forward_length")) {
            Some(v) if v.as_array().is_some() => v
                .as_array()
                .unwrap()
                .first()
                .and_then(|x| x.as_usize())
                .unwrap_or(0),
            Some(v) => v.as_usize().unwrap_or(0),
            None => 0,
        };
        let enable_moe_block = num_experts > 0;

        // Detect attention_k_eq_v by checking whether the first full-attention layer omits attn_v.weight
        let first_full = layer_types.iter().position(|t| t == "full_attention");
        let attention_k_eq_v = first_full
            .map(|idx| !gguf.contains(&format!("blk.{idx}.attn_v.weight")))
            .unwrap_or(false);

        let vocab_size = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(262_144);

        let bos_token_id = gguf
            .get_meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(2) as u32;
        let eos_token_id = gguf
            .get_meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(1) as u32;
        let pad_token_id = gguf
            .get_meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(0) as u32;

        let rope_freq_full = gguf
            .get_meta(&k("rope.freq_base"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1_000_000.0);
        let rope_freq_swa = gguf
            .get_meta(&k("rope.freq_base_swa"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0);

        let tie_word_embeddings = !is_embedding2 && !gguf.contains("output.weight");

        let diffusion = if is_diffusion {
            let meta_diff_usize = |suffix: &str, default: usize| -> usize {
                gguf.get_meta(&k(&format!("diffusion.{suffix}")))
                    .or_else(|| gguf.get_meta(&format!("diffusion.{suffix}")))
                    .and_then(|v| v.as_usize())
                    .unwrap_or(default)
            };
            let meta_diff_f32 = |suffix: &str, default: f32| -> f32 {
                gguf.get_meta(&k(&format!("diffusion.{suffix}")))
                    .or_else(|| gguf.get_meta(&format!("diffusion.{suffix}")))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(default)
            };
            let def = DiffusionConfig::default();
            Some(DiffusionConfig {
                canvas_length: meta_diff_usize("canvas_length", def.canvas_length).max(1),
                max_denoising_steps: meta_diff_usize("eb_max_steps", def.max_denoising_steps)
                    .max(1),
                t_min: meta_diff_f32("eb_t_min", def.t_min),
                t_max: meta_diff_f32("eb_t_max", def.t_max),
                entropy_bound: meta_diff_f32("eb_entropy_bound", def.entropy_bound),
                stability_threshold: meta_diff_usize(
                    "eb_stability_threshold",
                    def.stability_threshold,
                ),
                confidence_threshold: meta_diff_f32(
                    "eb_confidence_threshold",
                    def.confidence_threshold,
                ),
            })
        } else {
            None
        };

        let text_config = Gemma4TextConfig {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            hidden_activation: "gelu_pytorch_tanh".to_string(),
            max_position_embeddings: meta_usize("context_length", 131_072),
            rms_norm_eps,
            pad_token_id,
            bos_token_id,
            eos_token_ids: vec![eos_token_id],
            tie_word_embeddings,
            sliding_window,
            layer_types,
            final_logit_softcapping,
            use_bidirectional_attention: if is_embedding2 {
                Some("all".to_string())
            } else if enable_moe_block {
                Some("vision".to_string())
            } else {
                None
            },
            vocab_size_per_layer_input: vocab_size,
            hidden_size_per_layer_input,
            attention_k_eq_v: !is_embedding2 && attention_k_eq_v,
            num_kv_shared_layers,
            enable_moe_block,
            use_double_wide_mlp,
            num_experts,
            top_k_experts,
            moe_intermediate_size,
            sliding_rope: RopeParams {
                rope_type: "default".to_string(),
                rope_theta: rope_freq_swa,
                partial_rotary_factor: 1.0,
                factor: 1.0,
            },
            full_rope: RopeParams {
                rope_type: if is_embedding2 {
                    "default".to_string()
                } else {
                    "proportional".to_string()
                },
                rope_theta: rope_freq_full,
                partial_rotary_factor: if is_embedding2 { 1.0 } else { 0.25 },
                factor: 1.0,
            },
            is_bidirectional_encoder: is_embedding2,
            embedding_dim,
            diffusion,
        };

        Ok(Self {
            text_config,
            vision_config: None,
            audio_config: None,
            boi_token_id: 255_999,
            eoi_token_id: 258_882,
            image_token_id: 258_880,
            video_token_id: 258_884,
            boa_token_id: 256_000,
            eoa_token_id: 258_883,
            audio_token_id: 258_881,
            eos_token_ids: vec![eos_token_id],
            tie_word_embeddings,
        })
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let root = JsonValue::parse(text)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let is_embedding2 = root.get("model_type").and_then(|v| v.as_str())
            == Some("embedding_gemma2")
            || tc.get("model_type").and_then(|v| v.as_str()) == Some("embedding_gemma2_text");
        let is_diffusion = root.get("model_type").and_then(|v| v.as_str())
            == Some("diffusion_gemma")
            || tc.get("model_type").and_then(|v| v.as_str()) == Some("diffusion_gemma_text");

        let top_eos = parse_eos_ids(root.get("eos_token_id"));
        let text_eos = parse_eos_ids(tc.get("eos_token_id"));
        let eos_token_ids = if !top_eos.is_empty() {
            top_eos
        } else if !text_eos.is_empty() {
            text_eos
        } else {
            vec![1]
        };

        let num_hidden_layers = get_usize(tc, "num_hidden_layers", 30);
        let layer_types: Vec<String> = match tc.get("layer_types").and_then(|v| v.as_array()) {
            Some(arr) => arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
            None => {
                let mut v: Vec<String> = (0..num_hidden_layers)
                    .map(|i| {
                        if (i + 1) % 6 == 0 {
                            "full_attention".to_string()
                        } else {
                            "sliding_attention".to_string()
                        }
                    })
                    .collect();
                if let Some(last) = v.last_mut() {
                    *last = "full_attention".to_string();
                }
                v
            }
        };

        let rope_params = tc.get("rope_parameters");
        let sliding_rope = parse_rope(
            rope_params.and_then(|r| r.get("sliding_attention")),
            "default",
            10_000.0,
            1.0,
        );
        let full_rope = parse_rope(
            rope_params.and_then(|r| r.get("full_attention")),
            if is_embedding2 {
                "default"
            } else {
                "proportional"
            },
            1_000_000.0,
            if is_embedding2 { 1.0 } else { 0.25 },
        );

        let head_dim = get_usize(tc, "head_dim", 256);
        let first_full_cfg = layer_types
            .iter()
            .position(|t| t == "full_attention")
            .and_then(|idx| {
                tc.get("per_layer_config")
                    .and_then(|plc| plc.get(&idx.to_string()))
            });
        let global_head_dim = tc
            .get("global_head_dim")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                first_full_cfg
                    .and_then(|c| c.get("head_dim"))
                    .and_then(|v| v.as_usize())
            })
            .unwrap_or(512);
        let num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(|v| v.as_usize())
            .or_else(|| {
                first_full_cfg
                    .and_then(|c| c.get("num_key_value_heads"))
                    .and_then(|v| v.as_usize())
            });
        let tie_word_embeddings = if is_embedding2 {
            false
        } else {
            root.get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .or_else(|| tc.get("tie_word_embeddings").and_then(|v| v.as_bool()))
                .unwrap_or(true)
        };
        let embedding_dim = tc
            .get("embedding_dim")
            .and_then(|v| v.as_usize())
            .or(if is_embedding2 { Some(768) } else { None });

        let num_experts = get_usize(tc, "num_experts", 0);
        let diffusion = if is_diffusion {
            let mut def = DiffusionConfig::default();
            def.canvas_length = get_usize(&root, "canvas_length", def.canvas_length).max(1);
            Some(def)
        } else {
            None
        };

        let text_config = Gemma4TextConfig {
            vocab_size: get_usize(tc, "vocab_size", 262_144),
            hidden_size: get_usize(tc, "hidden_size", if is_embedding2 { 512 } else { 2304 }),
            intermediate_size: get_usize(
                tc,
                "intermediate_size",
                if is_embedding2 { 2048 } else { 9216 },
            ),
            num_hidden_layers,
            num_attention_heads: get_usize(tc, "num_attention_heads", 8),
            num_key_value_heads: get_usize(tc, "num_key_value_heads", 4),
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            hidden_activation: tc
                .get("hidden_activation")
                .and_then(|v| v.as_str())
                .unwrap_or("gelu_pytorch_tanh")
                .to_string(),
            max_position_embeddings: get_usize(tc, "max_position_embeddings", 131_072),
            rms_norm_eps: get_f32(tc, "rms_norm_eps", 1e-6),
            pad_token_id: get_usize(tc, "pad_token_id", 0) as u32,
            bos_token_id: get_usize(tc, "bos_token_id", 2) as u32,
            eos_token_ids: eos_token_ids.clone(),
            tie_word_embeddings,
            sliding_window: get_usize(tc, "sliding_window", 512),
            layer_types,
            final_logit_softcapping: if is_embedding2 {
                None
            } else {
                tc.get("final_logit_softcapping")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
            },
            use_bidirectional_attention: if is_embedding2 {
                Some("all".to_string())
            } else {
                tc.get("use_bidirectional_attention")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            },
            vocab_size_per_layer_input: get_usize(tc, "vocab_size_per_layer_input", 262_144),
            hidden_size_per_layer_input: get_usize(tc, "hidden_size_per_layer_input", 0),
            attention_k_eq_v: get_bool(tc, "attention_k_eq_v", is_diffusion),
            num_kv_shared_layers: get_usize(tc, "num_kv_shared_layers", 0),
            enable_moe_block: get_bool(tc, "enable_moe_block", num_experts > 0),
            use_double_wide_mlp: get_bool(tc, "use_double_wide_mlp", false),
            num_experts,
            top_k_experts: get_usize(tc, "top_k_experts", 0),
            moe_intermediate_size: get_usize(tc, "moe_intermediate_size", 0),
            sliding_rope,
            full_rope,
            is_bidirectional_encoder: is_embedding2,
            embedding_dim,
            diffusion,
        };

        let vision_config = match root.get("vision_config") {
            Some(vc) if !vc.is_null() => {
                let hidden_size = get_usize(vc, "hidden_size", 768);
                let num_attention_heads = get_usize(vc, "num_attention_heads", 12);
                let head_dim = get_usize(vc, "head_dim", hidden_size / num_attention_heads);
                let rope_theta = vc
                    .get("rope_parameters")
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(100.0);
                Some(Gemma4VisionConfig {
                    hidden_size,
                    intermediate_size: get_usize(vc, "intermediate_size", 3072),
                    num_hidden_layers: get_usize(vc, "num_hidden_layers", 16),
                    num_attention_heads,
                    num_key_value_heads: get_usize(vc, "num_key_value_heads", num_attention_heads),
                    head_dim,
                    hidden_activation: vc
                        .get("hidden_activation")
                        .and_then(|v| v.as_str())
                        .unwrap_or("gelu_pytorch_tanh")
                        .to_string(),
                    rms_norm_eps: get_f32(vc, "rms_norm_eps", 1e-6),
                    rope_theta,
                    pooling_kernel_size: get_usize(vc, "pooling_kernel_size", 3),
                    patch_size: get_usize(vc, "patch_size", 16),
                    position_embedding_size: get_usize(vc, "position_embedding_size", 10_240),
                    use_clipped_linears: get_bool(vc, "use_clipped_linears", false),
                    standardize: get_bool(vc, "standardize", false),
                    default_output_length: get_usize(vc, "default_output_length", 280),
                })
            }
            _ => None,
        };

        let audio_config = match root.get("audio_config") {
            Some(ac) if !ac.is_null() => {
                let channels = ac
                    .get("subsampling_conv_channels")
                    .and_then(|v| v.as_array())
                    .and_then(|a| {
                        if a.len() >= 2 {
                            Some([a[0].as_usize()?, a[1].as_usize()?])
                        } else {
                            None
                        }
                    })
                    .unwrap_or([128, 32]);
                Some(Gemma4AudioConfig {
                    hidden_size: get_usize(ac, "hidden_size", 1024),
                    num_hidden_layers: get_usize(ac, "num_hidden_layers", 12),
                    num_attention_heads: get_usize(ac, "num_attention_heads", 8),
                    hidden_act: ac
                        .get("hidden_act")
                        .and_then(|v| v.as_str())
                        .unwrap_or("silu")
                        .to_string(),
                    subsampling_conv_channels: channels,
                    conv_kernel_size: get_usize(ac, "conv_kernel_size", 5),
                    residual_weight: get_f32(ac, "residual_weight", 0.5),
                    attention_chunk_size: get_usize(ac, "attention_chunk_size", 12),
                    attention_context_left: get_usize(ac, "attention_context_left", 13),
                    attention_context_right: get_usize(ac, "attention_context_right", 0),
                    attention_logit_cap: get_f32(ac, "attention_logit_cap", 50.0),
                    attention_invalid_logits_value: get_f32(
                        ac,
                        "attention_invalid_logits_value",
                        -1.0e9,
                    ),
                    use_clipped_linears: get_bool(ac, "use_clipped_linears", true),
                    rms_norm_eps: get_f32(ac, "rms_norm_eps", 1e-6),
                    gradient_clipping: get_f32(ac, "gradient_clipping", 1.0e10),
                    output_proj_dims: get_usize(ac, "output_proj_dims", text_config.hidden_size),
                })
            }
            _ => None,
        };

        if text_config.layer_types.len() != text_config.num_hidden_layers {
            return Err(Error::Config(format!(
                "layer_types length ({}) != num_hidden_layers ({})",
                text_config.layer_types.len(),
                text_config.num_hidden_layers
            )));
        }

        Ok(Self {
            text_config,
            vision_config,
            audio_config,
            boi_token_id: get_usize(&root, "boi_token_id", 255_999) as u32,
            eoi_token_id: get_usize(&root, "eoi_token_id", 258_882) as u32,
            image_token_id: get_usize(&root, "image_token_id", 258_880) as u32,
            video_token_id: get_usize(&root, "video_token_id", 258_884) as u32,
            boa_token_id: get_usize(&root, "boa_token_id", 256_000) as u32,
            eoa_token_id: root
                .get("eoa_token_id")
                .or_else(|| root.get("eoa_token_index"))
                .and_then(|v| v.as_usize())
                .unwrap_or(258_883) as u32,
            audio_token_id: get_usize(&root, "audio_token_id", 258_881) as u32,
            eos_token_ids,
            tie_word_embeddings,
        })
    }
}

fn parse_rope(
    val: Option<&JsonValue>,
    def_type: &str,
    def_theta: f64,
    def_partial: f64,
) -> RopeParams {
    match val {
        Some(obj) => RopeParams {
            rope_type: obj
                .get("rope_type")
                .and_then(|v| v.as_str())
                .unwrap_or(def_type)
                .to_string(),
            rope_theta: obj
                .get("rope_theta")
                .and_then(|v| v.as_f64())
                .unwrap_or(def_theta),
            partial_rotary_factor: obj
                .get("partial_rotary_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(def_partial),
            factor: obj.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0),
        },
        None => RopeParams {
            rope_type: def_type.to_string(),
            rope_theta: def_theta,
            partial_rotary_factor: def_partial,
            factor: 1.0,
        },
    }
}

fn parse_eos_ids(val: Option<&JsonValue>) -> Vec<u32> {
    match val {
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_usize().map(|x| x as u32))
            .collect(),
        Some(v) => v.as_usize().map(|x| vec![x as u32]).unwrap_or_default(),
        None => Vec::new(),
    }
}

fn get_usize(v: &JsonValue, key: &str, default: usize) -> usize {
    v.get(key).and_then(|x| x.as_usize()).unwrap_or(default)
}

fn get_f32(v: &JsonValue, key: &str, default: f32) -> f32 {
    v.get(key)
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

fn get_bool(v: &JsonValue, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}
