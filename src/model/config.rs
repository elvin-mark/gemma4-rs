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
    /// True for encoder-free unified vision embedders (e.g. `google/gemma-4-12B-it`).
    pub is_unified: bool,
}

impl Gemma4VisionConfig {
    /// Merged patch edge size in pixels (`patch_size * pooling_kernel_size`, e.g. 48 for 12B).
    pub fn model_patch_size(&self) -> usize {
        self.patch_size * self.pooling_kernel_size
    }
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
    /// True for encoder-free unified raw-waveform audio embedders (e.g. `google/gemma-4-12B-it`).
    pub is_unified: bool,
    /// Raw 16 kHz waveform samples per soft token for unified audio (640 = 40 ms).
    pub audio_samples_per_token: usize,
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
        Self::from_json_str(&text)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("gemma4");
        if arch != "gemma4" && arch != "gemma-embedding2" {
            return Err(Error::Config(format!(
                "GGUF architecture '{arch}' is not 'gemma4' or 'gemma-embedding2'"
            )));
        }
        let is_embedding2 = arch == "gemma-embedding2";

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
            } else if enable_moe_block || attention_k_eq_v {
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
            attention_k_eq_v: get_bool(tc, "attention_k_eq_v", false),
            num_kv_shared_layers: get_usize(tc, "num_kv_shared_layers", 0),
            enable_moe_block: get_bool(tc, "enable_moe_block", false),
            use_double_wide_mlp: get_bool(tc, "use_double_wide_mlp", false),
            num_experts: get_usize(tc, "num_experts", 0),
            top_k_experts: get_usize(tc, "top_k_experts", 0),
            moe_intermediate_size: get_usize(tc, "moe_intermediate_size", 0),
            sliding_rope,
            full_rope,
            is_bidirectional_encoder: is_embedding2,
            embedding_dim,
        };

        let is_unified_root =
            root.get("model_type").and_then(|v| v.as_str()) == Some("gemma4_unified");

        let vision_config = match root.get("vision_config") {
            Some(vc) if !vc.is_null() => {
                let is_unified = is_unified_root
                    || vc.get("model_type").and_then(|v| v.as_str())
                        == Some("gemma4_unified_vision");
                let hidden_size = if is_unified {
                    vc.get("mm_embed_dim")
                        .and_then(|v| v.as_usize())
                        .or_else(|| vc.get("hidden_size").and_then(|v| v.as_usize()))
                        .unwrap_or(text_config.hidden_size)
                } else {
                    get_usize(vc, "hidden_size", 768)
                };
                let num_attention_heads = if is_unified {
                    0
                } else {
                    get_usize(vc, "num_attention_heads", 12)
                };
                let head_dim = if is_unified {
                    0
                } else {
                    get_usize(vc, "head_dim", hidden_size / num_attention_heads.max(1))
                };
                let rope_theta = vc
                    .get("rope_parameters")
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(100.0);
                let position_embedding_size = if is_unified {
                    vc.get("mm_posemb_size")
                        .and_then(|v| v.as_usize())
                        .or_else(|| vc.get("position_embedding_size").and_then(|v| v.as_usize()))
                        .unwrap_or(1120)
                } else {
                    get_usize(vc, "position_embedding_size", 10_240)
                };
                let default_output_length = vc
                    .get("num_soft_tokens")
                    .and_then(|v| v.as_usize())
                    .or_else(|| vc.get("default_output_length").and_then(|v| v.as_usize()))
                    .unwrap_or(280);
                Some(Gemma4VisionConfig {
                    hidden_size,
                    intermediate_size: if is_unified {
                        0
                    } else {
                        get_usize(vc, "intermediate_size", 3072)
                    },
                    num_hidden_layers: if is_unified {
                        0
                    } else {
                        get_usize(vc, "num_hidden_layers", 16)
                    },
                    num_attention_heads,
                    num_key_value_heads: if is_unified {
                        0
                    } else {
                        get_usize(vc, "num_key_value_heads", num_attention_heads)
                    },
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
                    position_embedding_size,
                    use_clipped_linears: get_bool(vc, "use_clipped_linears", false),
                    standardize: get_bool(vc, "standardize", false),
                    default_output_length,
                    is_unified,
                })
            }
            _ => None,
        };

        let audio_config = match root.get("audio_config") {
            Some(ac) if !ac.is_null() => {
                let is_unified = is_unified_root
                    || ac.get("model_type").and_then(|v| v.as_str())
                        == Some("gemma4_unified_audio");
                let audio_samples_per_token = ac
                    .get("audio_samples_per_token")
                    .or_else(|| ac.get("audio_embed_dim"))
                    .and_then(|v| v.as_usize())
                    .unwrap_or(640);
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
                    hidden_size: if is_unified {
                        ac.get("hidden_size")
                            .or_else(|| ac.get("audio_embed_dim"))
                            .and_then(|v| v.as_usize())
                            .unwrap_or(audio_samples_per_token)
                    } else {
                        get_usize(ac, "hidden_size", 1024)
                    },
                    num_hidden_layers: if is_unified {
                        0
                    } else {
                        get_usize(ac, "num_hidden_layers", 12)
                    },
                    num_attention_heads: if is_unified {
                        0
                    } else {
                        get_usize(ac, "num_attention_heads", 8)
                    },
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
                    output_proj_dims: get_usize(
                        ac,
                        "output_proj_dims",
                        if is_unified {
                            audio_samples_per_token
                        } else {
                            text_config.hidden_size
                        },
                    ),
                    is_unified,
                    audio_samples_per_token,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gemma4_unified_12b_config() {
        let json = r#"{
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "model_type": "gemma4_unified",
            "boi_token_id": 255999,
            "eoi_token_id": 258882,
            "image_token_id": 258880,
            "boa_token_id": 256000,
            "eoa_token_index": 258883,
            "audio_token_id": 258881,
            "eos_token_id": [1, 106],
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 3840,
                "intermediate_size": 15360,
                "num_hidden_layers": 6,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "attention_k_eq_v": true,
                "use_bidirectional_attention": "vision",
                "final_logit_softcapping": 30.0
            },
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "model_patch_size": 48,
                "mm_embed_dim": 3840,
                "mm_posemb_size": 1120,
                "num_soft_tokens": 280,
                "output_proj_dims": 3840,
                "rms_norm_eps": 1e-6
            },
            "audio_config": {
                "model_type": "gemma4_unified_audio",
                "audio_embed_dim": 640,
                "audio_samples_per_token": 640,
                "hidden_size": 640,
                "output_proj_dims": 640,
                "rms_norm_eps": 1e-6
            }
        }"#;
        let cfg = Gemma4Config::from_json_str(json).expect("parse gemma4_unified config");
        assert_eq!(cfg.text_config.hidden_size, 3840);
        assert!(cfg.text_config.attention_k_eq_v);
        assert_eq!(cfg.text_config.num_global_key_value_heads, Some(1));
        assert_eq!(
            cfg.text_config.use_bidirectional_attention.as_deref(),
            Some("vision")
        );
        assert_eq!(cfg.eoa_token_id, 258883);

        let vc = cfg.vision_config.expect("vision_config");
        assert!(vc.is_unified);
        assert_eq!(vc.patch_size, 16);
        assert_eq!(vc.pooling_kernel_size, 3);
        assert_eq!(vc.model_patch_size(), 48);
        assert_eq!(vc.hidden_size, 3840);
        assert_eq!(vc.position_embedding_size, 1120);
        assert_eq!(vc.default_output_length, 280);

        let ac = cfg.audio_config.expect("audio_config");
        assert!(ac.is_unified);
        assert_eq!(ac.audio_samples_per_token, 640);
        assert_eq!(ac.hidden_size, 640);
        assert_eq!(ac.output_proj_dims, 640);
    }

    #[test]
    fn parses_gemma4_31b_dense_config() {
        let json = r#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "audio_config": null,
            "boi_token_id": 255999,
            "eoi_token_id": 258882,
            "image_token_id": 258880,
            "eos_token_id": [1, 106],
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 5376,
                "intermediate_size": 21504,
                "num_hidden_layers": 60,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "max_position_embeddings": 262144,
                "attention_k_eq_v": true,
                "enable_moe_block": false,
                "hidden_size_per_layer_input": 0,
                "num_kv_shared_layers": 0,
                "use_double_wide_mlp": false,
                "use_bidirectional_attention": "vision",
                "final_logit_softcapping": 30.0
            },
            "vision_config": {
                "model_type": "gemma4_vision",
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "head_dim": 72,
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "position_embedding_size": 10240,
                "default_output_length": 280,
                "standardize": true,
                "use_clipped_linears": false,
                "rms_norm_eps": 1e-6
            }
        }"#;
        let cfg = Gemma4Config::from_json_str(json).expect("parse gemma4 31b config");
        let tc = &cfg.text_config;
        assert_eq!(tc.hidden_size, 5376);
        assert_eq!(tc.intermediate_size, 21504);
        assert_eq!(tc.num_hidden_layers, 60);
        assert_eq!(tc.num_attention_heads, 32);
        assert_eq!(tc.num_key_value_heads, 16);
        assert_eq!(tc.num_global_key_value_heads, Some(4));
        assert!(tc.attention_k_eq_v);
        assert!(!tc.enable_moe_block);
        assert_eq!(tc.hidden_size_per_layer_input, 0);
        assert_eq!(tc.num_kv_shared_layers, 0);
        assert_eq!(tc.use_bidirectional_attention.as_deref(), Some("vision"));
        assert_eq!(tc.layer_num_kv_heads(0), 16); // sliding
        assert_eq!(tc.layer_num_kv_heads(5), 4); // full
        assert_eq!(tc.layer_head_dim(0), 256);
        assert_eq!(tc.layer_head_dim(5), 512);

        let vc = cfg.vision_config.expect("vision_config");
        assert!(!vc.is_unified);
        assert!(vc.standardize);
        assert!(!vc.use_clipped_linears);
        assert_eq!(vc.hidden_size, 1152);
        assert_eq!(vc.num_hidden_layers, 27);
        assert!(cfg.audio_config.is_none());
    }
}
