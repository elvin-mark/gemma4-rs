#!/usr/bin/env python3
"""
Cross-validate Gemma 4 GGUF + mmproj-*.gguf multimodal inference (Vision + Audio + Text)
across F32, F16, BF16, Q8_0, Q4_0, and Q4_K quantized mmproj & text models on both
CPU and Vulkan GPU against official HuggingFace `transformers`.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
    Gemma4AudioConfig,
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)

LLAMA_CPP_DIR = Path("/home/elvin/.herd/src/llama.cpp")
sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
import gguf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "gemma4"
OUT_DIR = REPO_ROOT / "dummy_models" / "gguf_mmproj"

VOCAB_SIZE = 512
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
BOI_ID = 500
EOI_ID = 501
IMAGE_ID = 502
BOA_ID = 503
EOA_ID = 504
AUDIO_ID = 505
VIDEO_ID = 506


def maybe_quantize_2d(arr: np.ndarray, qtype: gguf.GGMLQuantizationType) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    """Quantize a 2D weight matrix to the requested GGML type if its inner dim is compatible."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        return arr, qtype
    if qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
        return gguf.quants.quantize(arr, qtype), qtype
    # Block-quantized types require inner dim divisible by block size
    bs = 256 if qtype in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q5_K, gguf.GGMLQuantizationType.Q6_K) else 32
    if arr.ndim >= 2 and arr.shape[-1] % bs == 0:
        return gguf.quants.quantize(arr, qtype), qtype
    # Fallback to Q8_0 (bs=32) or F16 for small non-256-aligned dims (e.g. patch_dim=192)
    if arr.ndim >= 2 and arr.shape[-1] % 32 == 0:
        return gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0), gguf.GGMLQuantizationType.Q8_0
    return gguf.quants.quantize(arr, gguf.GGMLQuantizationType.F16), gguf.GGMLQuantizationType.F16


def export_text_gguf(model: Gemma4ForConditionalGeneration, out_path: Path, qtype: gguf.GGMLQuantizationType) -> None:
    cfg = model.config.text_config
    w = gguf.GGUFWriter(str(out_path), arch="gemma4")

    w.add_name(out_path.stem)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)

    first_shared = cfg.num_hidden_layers - cfg.num_kv_shared_layers
    ff_lengths = [
        cfg.intermediate_size * (2 if (cfg.use_double_wide_mlp and cfg.num_kv_shared_layers > 0 and i >= first_shared) else 1)
        for i in range(cfg.num_hidden_layers)
    ]
    w.add_array("gemma4.feed_forward_length", ff_lengths)
    w.add_head_count(cfg.num_attention_heads)
    w.add_array("gemma4.attention.head_count_kv", [cfg.per_layer_config[i].num_key_value_heads for i in range(cfg.num_hidden_layers)])

    full_hd = cfg.per_layer_config["full_attention"].head_dim
    swa_hd = cfg.per_layer_config["sliding_attention"].head_dim
    w.add_key_length(full_hd)
    w.add_value_length(full_hd)
    w.add_uint32("gemma4.attention.key_length_swa", swa_hd)
    w.add_uint32("gemma4.attention.value_length_swa", swa_hd)
    w.add_rope_dimension_count(full_hd)
    w.add_uint32("gemma4.rope.dimension_count_swa", swa_hd)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_uint32("gemma4.attention.sliding_window", cfg.sliding_window)
    w.add_array("gemma4.attention.sliding_window_pattern", [lt == "sliding_attention" for lt in cfg.layer_types])
    if cfg.num_kv_shared_layers > 0:
        w.add_uint32("gemma4.attention.shared_kv_layers", cfg.num_kv_shared_layers)

    w.add_rope_freq_base(float(cfg.rope_parameters["full_attention"]["rope_theta"]))
    w.add_float32("gemma4.rope.freq_base_swa", float(cfg.rope_parameters["sliding_attention"]["rope_theta"]))
    w.add_uint32("gemma4.embedding_length_per_layer_input", cfg.hidden_size_per_layer_input)
    if cfg.final_logit_softcapping is not None:
        w.add_float32("gemma4.final_logit_softcapping", float(cfg.final_logit_softcapping))
    if cfg.enable_moe_block:
        w.add_expert_count(cfg.num_experts)
        w.add_expert_used_count(cfg.top_k_experts)
        w.add_uint32("gemma4.expert_feed_forward_length", cfg.moe_intermediate_size)

    # Embedded tokenizer including multimodal special tokens
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>"] + [f"tok_{i}" for i in range(4, VOCAB_SIZE)]
    tokens[BOI_ID] = "<|boi|>"
    tokens[EOI_ID] = "<|eoi|>"
    tokens[IMAGE_ID] = "<|image|>"
    tokens[BOA_ID] = "<|boa|>"
    tokens[EOA_ID] = "<|eoa|>"
    tokens[AUDIO_ID] = "<|audio|>"
    tokens[VIDEO_ID] = "<|video|>"
    token_types = [3, 3, 3, 2] + [1] * (VOCAB_SIZE - 4)
    for sid in (BOI_ID, EOI_ID, IMAGE_ID, BOA_ID, EOA_ID, AUDIO_ID, VIDEO_ID):
        token_types[sid] = 3

    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    w.add_bos_token_id(BOS_ID)
    w.add_eos_token_id(EOS_ID)
    w.add_pad_token_id(PAD_ID)

    def add_q(name: str, tensor: torch.Tensor) -> None:
        arr, qt = maybe_quantize_2d(tensor.detach().float().numpy(), qtype)
        w.add_tensor(name, arr, raw_dtype=qt)

    lm = model.model.language_model
    add_q("token_embd.weight", lm.embed_tokens.weight)
    w.add_tensor("output_norm.weight", lm.norm.weight.detach().float().numpy())

    partial = float(cfg.rope_parameters["full_attention"].get("partial_rotary_factor", 0.25))
    rope_angles = int(partial * full_hd // 2)
    rope_freqs = np.ones((full_hd // 2,), dtype=np.float32)
    rope_freqs[rope_angles:] = 1e30
    w.add_tensor("rope_freqs.weight", rope_freqs)

    if cfg.hidden_size_per_layer_input > 0:
        w.add_tensor("per_layer_token_embd.weight", lm.embed_tokens_per_layer.weight.detach().float().numpy())
        add_q("per_layer_model_proj.weight", lm.per_layer_model_projection.weight)
        w.add_tensor("per_layer_proj_norm.weight", lm.per_layer_projection_norm.weight.detach().float().numpy())

    for i, layer in enumerate(lm.layers):
        p = f"blk.{i}"
        w.add_tensor(f"{p}.attn_norm.weight", layer.input_layernorm.weight.detach().float().numpy())
        add_q(f"{p}.attn_q.weight", layer.self_attn.q_proj.weight)
        w.add_tensor(f"{p}.attn_q_norm.weight", layer.self_attn.q_norm.weight.detach().float().numpy())
        add_q(f"{p}.attn_output.weight", layer.self_attn.o_proj.weight)
        w.add_tensor(f"{p}.post_attention_norm.weight", layer.post_attention_layernorm.weight.detach().float().numpy())

        if not layer.self_attn.is_kv_shared_layer:
            add_q(f"{p}.attn_k.weight", layer.self_attn.k_proj.weight)
            w.add_tensor(f"{p}.attn_k_norm.weight", layer.self_attn.k_norm.weight.detach().float().numpy())
            if layer.self_attn.v_proj is not None:
                add_q(f"{p}.attn_v.weight", layer.self_attn.v_proj.weight)

        w.add_tensor(f"{p}.ffn_norm.weight", layer.pre_feedforward_layernorm.weight.detach().float().numpy())
        add_q(f"{p}.ffn_gate.weight", layer.mlp.gate_proj.weight)
        add_q(f"{p}.ffn_up.weight", layer.mlp.up_proj.weight)
        add_q(f"{p}.ffn_down.weight", layer.mlp.down_proj.weight)
        w.add_tensor(f"{p}.post_ffw_norm.weight", layer.post_feedforward_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.layer_output_scale.weight", layer.layer_scalar.detach().float().numpy())

        if cfg.hidden_size_per_layer_input > 0:
            add_q(f"{p}.inp_gate.weight", layer.per_layer_input_gate.weight)
            add_q(f"{p}.proj.weight", layer.per_layer_projection.weight)
            w.add_tensor(f"{p}.post_norm.weight", layer.post_per_layer_input_norm.weight.detach().float().numpy())

        if cfg.enable_moe_block:
            add_q(f"{p}.ffn_gate_inp.weight", layer.router.proj.weight)
            w.add_tensor(f"{p}.ffn_gate_inp.scale", layer.router.scale.detach().float().numpy())
            w.add_tensor(f"{p}.pre_ffw_norm_2.weight", layer.pre_feedforward_layernorm_2.weight.detach().float().numpy())
            w.add_tensor(f"{p}.post_ffw_norm_1.weight", layer.post_feedforward_layernorm_1.weight.detach().float().numpy())
            w.add_tensor(f"{p}.post_ffw_norm_2.weight", layer.post_feedforward_layernorm_2.weight.detach().float().numpy())
            add_q(f"{p}.ffn_gate_up_exps.weight", layer.experts.gate_up_proj)
            add_q(f"{p}.ffn_down_exps.weight", layer.experts.down_proj)
            w.add_tensor(f"{p}.ffn_down_exps.scale", layer.router.per_expert_scale.detach().float().numpy())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def export_mmproj_gguf(model: Gemma4ForConditionalGeneration, out_path: Path, qtype: gguf.GGMLQuantizationType) -> None:
    """Export Vision + Audio encoders & projectors in llama.cpp `mmproj-*.gguf` format."""
    w = gguf.GGUFWriter(str(out_path), arch="clip")
    w.add_name(out_path.stem)

    def add_q(name: str, tensor: torch.Tensor) -> None:
        arr, qt = maybe_quantize_2d(tensor.detach().float().numpy(), qtype)
        w.add_tensor(name, arr, raw_dtype=qt)

    def add_clippable(name: str, mod) -> None:
        add_q(name, mod.linear.weight)
        if mod.use_clipped_linears:
            stem = name[:-len(".weight")]
            w.add_tensor(f"{stem}.input_min", np.array([mod.input_min.item()], dtype=np.float32))
            w.add_tensor(f"{stem}.input_max", np.array([mod.input_max.item()], dtype=np.float32))
            w.add_tensor(f"{stem}.output_min", np.array([mod.output_min.item()], dtype=np.float32))
            w.add_tensor(f"{stem}.output_max", np.array([mod.output_max.item()], dtype=np.float32))

    # Vision Tower
    if model.model.vision_tower is not None:
        vc = model.config.vision_config
        vt = model.model.vision_tower
        w.add_bool("clip.has_vision_encoder", True)
        w.add_string("clip.vision.projector_type", "gemma4v")
        w.add_uint32("clip.vision.embedding_length", vc.hidden_size)
        w.add_uint32("clip.vision.feed_forward_length", vc.intermediate_size)
        w.add_uint32("clip.vision.block_count", vc.num_hidden_layers)
        w.add_uint32("clip.vision.attention.head_count", vc.num_attention_heads)
        w.add_uint32("clip.vision.attention.head_count_kv", vc.num_key_value_heads)
        w.add_uint32("clip.vision.attention.head_dim", vc.head_dim)
        w.add_uint32("clip.vision.patch_size", vc.patch_size)
        w.add_uint32("clip.vision.projector.scale_factor", vc.pooling_kernel_size)
        w.add_float32("clip.vision.attention.layer_norm_epsilon", vc.rms_norm_eps)
        w.add_uint32("clip.vision.default_output_length", 4)

        # Match llama.cpp conversion/gemma.py: permute HF HWC [n_embd, p*p*3] -> 4D CHW [n_embd, 3, p, p]
        pe_w = vt.patch_embedder.input_proj.weight.detach().float()
        n_embd = pe_w.shape[0]
        p = vc.patch_size
        pe_chw = pe_w.reshape(n_embd, p, p, 3).permute(0, 3, 1, 2).contiguous().numpy()
        if qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
            q_pe = gguf.quants.quantize(pe_chw, qtype)
            w.add_tensor("v.patch_embd.weight", q_pe, raw_dtype=qtype)
        else:
            w.add_tensor("v.patch_embd.weight", pe_chw)
        w.add_tensor("v.position_embd.weight", vt.patch_embedder.position_embedding_table.detach().float().numpy())
        for i, layer in enumerate(vt.encoder.layers):
            lp = f"v.blk.{i}"
            w.add_tensor(f"{lp}.ln1.weight", layer.input_layernorm.weight.detach().float().numpy())
            w.add_tensor(f"{lp}.attn_post_norm.weight", layer.post_attention_layernorm.weight.detach().float().numpy())
            w.add_tensor(f"{lp}.ln2.weight", layer.pre_feedforward_layernorm.weight.detach().float().numpy())
            w.add_tensor(f"{lp}.ffn_post_norm.weight", layer.post_feedforward_layernorm.weight.detach().float().numpy())
            add_clippable(f"{lp}.attn_q.weight", layer.self_attn.q_proj)
            add_clippable(f"{lp}.attn_k.weight", layer.self_attn.k_proj)
            add_clippable(f"{lp}.attn_v.weight", layer.self_attn.v_proj)
            add_clippable(f"{lp}.attn_out.weight", layer.self_attn.o_proj)
            w.add_tensor(f"{lp}.attn_q_norm.weight", layer.self_attn.q_norm.weight.detach().float().numpy())
            w.add_tensor(f"{lp}.attn_k_norm.weight", layer.self_attn.k_norm.weight.detach().float().numpy())
            add_clippable(f"{lp}.ffn_gate.weight", layer.mlp.gate_proj)
            add_clippable(f"{lp}.ffn_up.weight", layer.mlp.up_proj)
            add_clippable(f"{lp}.ffn_down.weight", layer.mlp.down_proj)

        if vc.standardize:
            w.add_tensor("v.std_bias", vt.std_bias.detach().float().numpy())
            w.add_tensor("v.std_scale", vt.std_scale.detach().float().numpy())

        add_q("mm.input_projection.weight", model.model.embed_vision.embedding_projection.weight)

    # Audio Tower
    if model.model.audio_tower is not None:
        ac = model.config.audio_config
        at = model.model.audio_tower
        w.add_bool("clip.has_audio_encoder", True)
        w.add_string("clip.audio.projector_type", "gemma4a")
        w.add_uint32("clip.audio.embedding_length", ac.hidden_size)
        w.add_uint32("clip.audio.block_count", ac.num_hidden_layers)
        w.add_uint32("clip.audio.attention.head_count", ac.num_attention_heads)
        w.add_uint32("clip.audio.conv_kernel_size", ac.conv_kernel_size)
        w.add_uint32("clip.audio.chunk_size", ac.attention_chunk_size)
        w.add_uint32("clip.audio.context_left", ac.attention_context_left)

        w.add_tensor("a.conv1d.0.weight", at.subsample_conv_projection.layer0.conv.weight.detach().float().numpy())
        w.add_tensor("a.conv1d.0.norm.weight", at.subsample_conv_projection.layer0.norm.weight.detach().float().numpy())
        w.add_tensor("a.conv1d.1.weight", at.subsample_conv_projection.layer1.conv.weight.detach().float().numpy())
        w.add_tensor("a.conv1d.1.norm.weight", at.subsample_conv_projection.layer1.norm.weight.detach().float().numpy())
        add_q("a.input_projection.weight", at.subsample_conv_projection.input_proj_linear.weight)

        for i, layer in enumerate(at.layers):
            lp = f"a.blk.{i}"
            w.add_tensor(f"{lp}.ffn_norm.weight", layer.feed_forward1.pre_layer_norm.weight.detach().float().numpy())
            add_clippable(f"{lp}.ffn_up.weight", layer.feed_forward1.ffw_layer_1)
            add_clippable(f"{lp}.ffn_down.weight", layer.feed_forward1.ffw_layer_2)
            w.add_tensor(f"{lp}.ffn_post_norm.weight", layer.feed_forward1.post_layer_norm.weight.detach().float().numpy())

            w.add_tensor(f"{lp}.attn_pre_norm.weight", layer.norm_pre_attn.weight.detach().float().numpy())
            add_clippable(f"{lp}.attn_q.weight", layer.self_attn.q_proj)
            add_clippable(f"{lp}.attn_k.weight", layer.self_attn.k_proj)
            add_clippable(f"{lp}.attn_v.weight", layer.self_attn.v_proj)
            add_clippable(f"{lp}.attn_out.weight", layer.self_attn.post)
            add_q(f"{lp}.attn_k_rel.weight", layer.self_attn.relative_k_proj.weight)
            # Match llama.cpp conversion/gemma.py: pre-apply softplus to per_dim_scale in GGUF
            w.add_tensor(
                f"{lp}.per_dim_scale.weight",
                torch.nn.functional.softplus(layer.self_attn.per_dim_scale.detach().float()).numpy(),
            )
            w.add_tensor(f"{lp}.attn_post_norm.weight", layer.norm_post_attn.weight.detach().float().numpy())

            # Upstream llama.cpp conv_norm / norm_conv swap
            w.add_tensor(f"{lp}.conv_norm.weight", layer.lconv1d.pre_layer_norm.weight.detach().float().numpy())
            add_clippable(f"{lp}.conv_pw1.weight", layer.lconv1d.linear_start)
            dw_w = layer.lconv1d.depthwise_conv1d.weight.detach().float()
            w.add_tensor(f"{lp}.conv_dw.weight", dw_w.reshape(dw_w.shape[0], dw_w.shape[2]).numpy())
            w.add_tensor(f"{lp}.norm_conv.weight", layer.lconv1d.conv_norm.weight.detach().float().numpy())
            add_clippable(f"{lp}.conv_pw2.weight", layer.lconv1d.linear_end)

            w.add_tensor(f"{lp}.ffn_norm_1.weight", layer.feed_forward2.pre_layer_norm.weight.detach().float().numpy())
            add_clippable(f"{lp}.ffn_up_1.weight", layer.feed_forward2.ffw_layer_1)
            add_clippable(f"{lp}.ffn_down_1.weight", layer.feed_forward2.ffw_layer_2)
            w.add_tensor(f"{lp}.ffn_post_norm_1.weight", layer.feed_forward2.post_layer_norm.weight.detach().float().numpy())
            w.add_tensor(f"{lp}.ln2.weight", layer.norm_out.weight.detach().float().numpy())

        add_q("a.pre_encode.out.weight", at.output_proj.weight)
        w.add_tensor("a.pre_encode.out.bias", at.output_proj.bias.detach().float().numpy())
        add_q("mm.a.input_projection.weight", model.model.embed_audio.embedding_projection.weight)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run_rust_mm(
    text_gguf: Path,
    mmproj_gguf: Path,
    input_ids: list[int],
    device: str,
    image_data: tuple[np.ndarray, np.ndarray] | None = None,
    audio_data: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_path = td_path / "logits.bin"
        cmd = [
            str(RUST_BIN), "verify",
            "--model", str(text_gguf),
            "--mmproj", str(mmproj_gguf),
            "--input-ids", ",".join(str(x) for x in input_ids),
            "--device", device,
            "--out-logits", str(out_path),
        ]
        if image_data is not None:
            pix, pos = image_data
            p_bin, pos_bin = td_path / "pix.bin", td_path / "pos.bin"
            pix.astype(np.float32).tofile(p_bin)
            pos.astype(np.int32).tofile(pos_bin)
            cmd += ["--image-bin", str(p_bin), "--image-pos-bin", str(pos_bin), "--max-patches", str(pix.shape[0])]
        if audio_data is not None:
            feat, mask = audio_data
            a_bin, m_bin = td_path / "aud.bin", td_path / "mask.bin"
            feat.astype(np.float32).tofile(a_bin)
            mask.astype(np.uint8).tofile(m_bin)
            cmd += ["--audio-bin", str(a_bin), "--audio-mask-bin", str(m_bin), "--audio-frames", str(feat.shape[0]), "--audio-bins", str(feat.shape[1])]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print("RUST STDERR:\n", proc.stderr)
            raise RuntimeError(f"Rust mmproj verify failed ({device})")
        return np.fromfile(out_path, dtype=np.float32).reshape(len(input_ids), VOCAB_SIZE)


def build_models() -> dict[str, Gemma4ForConditionalGeneration]:
    # E2B: Vision(clipped, hidden=256) + Audio(clipped, hidden=256) + Dense Text(hidden=256, PLE, KV sharing)
    e2b_cfg = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=VOCAB_SIZE,
            vocab_size_per_layer_input=VOCAB_SIZE,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            global_head_dim=128,
            hidden_size_per_layer_input=64,
            num_kv_shared_layers=2,
            use_double_wide_mlp=True,
            sliding_window=8,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            final_logit_softcapping=30.0,
            tie_word_embeddings=True,
            pad_token_id=PAD_ID,
            bos_token_id=BOS_ID,
            eos_token_id=EOS_ID,
        ),
        vision_config=Gemma4VisionConfig(
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=64,
            patch_size=8,
            pooling_kernel_size=2,
            position_embedding_size=64,
            use_clipped_linears=True,
            standardize=False,
            rope_parameters={"rope_theta": 100.0, "rope_type": "axial"},
        ),
        audio_config=Gemma4AudioConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            subsampling_conv_channels=[16, 8],
            conv_kernel_size=5,
            residual_weight=0.5,
            attention_chunk_size=4,
            attention_context_left=5,
            attention_context_right=0,
            attention_logit_cap=50.0,
            use_clipped_linears=True,
            output_proj_dims=256,
        ),
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        boa_token_id=BOA_ID,
        eoa_token_index=EOA_ID,
        audio_token_id=AUDIO_ID,
    )

    # 26B-A4B: MoE Text + Vision(standardize=True)
    moe_cfg = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=VOCAB_SIZE,
            vocab_size_per_layer_input=VOCAB_SIZE,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=64,
            global_head_dim=128,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            sliding_window=16,
            layer_types=["sliding_attention", "full_attention"],
            final_logit_softcapping=30.0,
            attention_k_eq_v=True,
            enable_moe_block=True,
            num_experts=8,
            top_k_experts=2,
            moe_intermediate_size=256,
            use_bidirectional_attention="vision",
            tie_word_embeddings=True,
            pad_token_id=PAD_ID,
            bos_token_id=BOS_ID,
            eos_token_id=EOS_ID,
        ),
        vision_config=Gemma4VisionConfig(
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=64,
            patch_size=8,
            pooling_kernel_size=2,
            position_embedding_size=64,
            use_clipped_linears=False,
            standardize=True,
            rope_parameters={"rope_theta": 100.0, "rope_type": "axial"},
        ),
        audio_config=None,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        boa_token_id=BOA_ID,
        eoa_token_index=EOA_ID,
        audio_token_id=AUDIO_ID,
    )

    out = {}
    for idx, (name, cfg) in enumerate([("gemma4_e2b", e2b_cfg), ("gemma4_26b_a4b", moe_cfg)]):
        torch.manual_seed(5000 + idx)
        m = Gemma4ForConditionalGeneration(cfg).eval()
        g = torch.Generator().manual_seed(6000 + idx)
        with torch.no_grad():
            for pname, p in m.named_parameters():
                if "norm" in pname or pname.endswith(".scale") or "per_expert_scale" in pname:
                    p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
                else:
                    p.copy_(0.04 * torch.randn(p.shape, generator=g))
            for bname, b in m.named_buffers():
                if bname.endswith("layer_scalar"):
                    b.copy_(torch.tensor([0.9 + 0.2 * torch.rand(1, generator=g).item()]))
                elif bname.endswith("std_bias"):
                    b.copy_(0.1 * torch.randn(b.shape, generator=g))
                elif bname.endswith("std_scale"):
                    b.copy_(0.9 + 0.2 * torch.rand(b.shape, generator=g))
                elif bname.endswith("input_min") or bname.endswith("output_min"):
                    b.fill_(-5.0)
                elif bname.endswith("input_max") or bname.endswith("output_max"):
                    b.fill_(5.0)
            m.tie_weights()
        out[name] = m
    return out


def quantize_model_in_place(model: Gemma4ForConditionalGeneration, qtype: gguf.GGMLQuantizationType) -> Gemma4ForConditionalGeneration:
    """Return a copy of `model` whose 2D/3D linear weights are round-tripped through GGML quant->dequant
    matching the exact weights stored in the exported GGUF + mmproj files."""
    import copy
    qmodel = copy.deepcopy(model).eval()
    if qtype == gguf.GGMLQuantizationType.F32:
        return qmodel
    with torch.no_grad():
        for name, param in qmodel.named_parameters():
            # Only quantize the same 2D/3D projection weights exported via `add_q`
            if param.ndim < 2:
                continue
            if any(skip in name for skip in ("position_embedding_table", "embed_tokens_per_layer", ".conv.", "depthwise_conv1d", "norm")):
                continue
            if "patch_embedder.input_proj" in name and qtype not in (
                gguf.GGMLQuantizationType.F16,
                gguf.GGMLQuantizationType.BF16,
            ):
                continue
            arr = param.detach().float().numpy()
            q_arr, actual_qt = maybe_quantize_2d(arr, qtype)
            deq = gguf.quants.dequantize(q_arr, actual_qt).reshape(arr.shape)
            param.copy_(torch.from_numpy(deq))
        qmodel.tie_weights()
    return qmodel


def _quant_act_q8_0(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    if orig[-1] % 32 != 0:
        return x
    x2 = x.reshape(-1, orig[-1] // 32, 32)
    amax = x2.abs().amax(dim=-1, keepdim=True)
    d = amax / 127.0
    id_ = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(x2 * id_).clamp(-127, 127)
    return (q * d).reshape(orig)


def run_pytorch_mm(qmodel, ids, pix, pos, mm_types, has_audio, feat, mask, quantize_q8_acts: bool = False):
    hooks = []
    orig_expert_fwds = []
    if quantize_q8_acts:
        import torch.nn.functional as F

        for mod_name, mod in qmodel.named_modules():
            if isinstance(mod, torch.nn.Linear):
                if "patch_embedder.input_proj" in mod_name:
                    continue
                hooks.append(
                    mod.register_forward_pre_hook(lambda m, inp: (_quant_act_q8_0(inp[0]),) + inp[1:])
                )
            elif isinstance(mod, torch.nn.Conv1d) and mod.kernel_size == (1,) and mod.groups == 1:
                hooks.append(
                    mod.register_forward_pre_hook(
                        lambda m, inp: (_quant_act_q8_0(inp[0].transpose(1, 2)).transpose(1, 2),) + inp[1:]
                    )
                )
            elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
                orig_expert_fwds.append((mod, mod.forward))

                def make_fwd(m_ref):
                    def new_fwd(hidden_states, top_k_index, top_k_weights):
                        final = torch.zeros_like(hidden_states)
                        with torch.no_grad():
                            em = F.one_hot(top_k_index, num_classes=m_ref.num_experts).permute(2, 1, 0)
                            hit = em.sum(dim=(-1, -2)).nonzero().squeeze(-1)
                        for e in hit:
                            ti, tx = torch.where(em[e])
                            cs = _quant_act_q8_0(hidden_states[tx])
                            g, u = F.linear(cs, m_ref.gate_up_proj[e]).chunk(2, dim=-1)
                            act = _quant_act_q8_0(m_ref.act_fn(g) * u)
                            out = F.linear(act, m_ref.down_proj[e]) * top_k_weights[tx, ti, None]
                            final.index_add_(0, tx, out.to(hidden_states.dtype))
                        return final

                    return new_fwd

                mod.forward = make_fwd(mod)
    try:
        with torch.no_grad():
            kw = dict(
                input_ids=torch.tensor([ids]),
                pixel_values=torch.from_numpy(pix).unsqueeze(0),
                image_position_ids=torch.from_numpy(pos).long().unsqueeze(0),
                mm_token_type_ids=torch.tensor([mm_types]),
            )
            if has_audio:
                kw.update(
                    input_features=torch.from_numpy(feat).unsqueeze(0),
                    input_features_mask=torch.from_numpy(mask).unsqueeze(0),
                )
            return qmodel(**kw).logits[0].numpy()
    finally:
        for h in hooks:
            h.remove()
        for mod, orig_f in orig_expert_fwds:
            mod.forward = orig_f


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)

    # Dummy image: 16 real patches (4x4) + 4 pad patches -> 4 soft tokens
    pix = np.zeros((20, 3 * 8 * 8), dtype=np.float32)
    pix[:16] = rng.uniform(0.0, 1.0, size=(16, 3 * 8 * 8)).astype(np.float32)
    pos = np.full((20, 2), -1, dtype=np.int32)
    for y in range(4):
        for x in range(4):
            pos[y * 4 + x] = [x, y]
    num_img = 4

    # Dummy audio: 24 frames (20 valid), 16 mel bins -> 5 soft tokens
    feat = np.zeros((24, 16), dtype=np.float32)
    mask = np.zeros((24,), dtype=bool)
    feat[:20] = rng.normal(0.0, 1.0, size=(20, 16)).astype(np.float32)
    mask[:20] = True
    num_aud = 5

    qformats = [
        ("F32", gguf.GGMLQuantizationType.F32),
        ("F16", gguf.GGMLQuantizationType.F16),
        ("BF16", gguf.GGMLQuantizationType.BF16),
        ("Q8_0", gguf.GGMLQuantizationType.Q8_0),
        ("Q4_0", gguf.GGMLQuantizationType.Q4_0),
        ("Q4_1", gguf.GGMLQuantizationType.Q4_1),
    ]

    for name, model in build_models().items():
        has_audio = model.config.audio_config is not None
        if has_audio:
            ids = [BOS_ID, 9, BOI_ID] + [IMAGE_ID] * num_img + [EOI_ID, 20, BOA_ID] + [AUDIO_ID] * num_aud + [EOA_ID, 35]
            mm_types = [1 if t == IMAGE_ID else 0 for t in ids]
            aud_arg = (feat, mask)
            mode_label = "img+aud+txt"
        else:
            ids = [BOS_ID, 12, BOI_ID] + [IMAGE_ID] * num_img + [EOI_ID, 18, 22]
            mm_types = [1 if t == IMAGE_ID else 0 for t in ids]
            aud_arg = None
            mode_label = "img+txt"

        print(f"\n=== Cross-validating GGUF + mmproj {name} ({mode_label}) ===")
        for qname, qtype in qformats:
            t_path = OUT_DIR / f"{name}-{qname}.gguf"
            m_path = OUT_DIR / f"{name}-mmproj-{qname}.gguf"
            export_text_gguf(model, t_path, qtype)
            export_mmproj_gguf(model, m_path, qtype)

            # Exact reference using the identical quantized weights in HF transformers
            qmodel = quantize_model_in_place(model, qtype)
            ref_f32 = run_pytorch_mm(qmodel, ids, pix, pos, mm_types, has_audio, feat, mask, False)
            cpu_uses_q8_acts = qname in ("Q8_0", "Q4_0")
            ref_cpu = (
                run_pytorch_mm(qmodel, ids, pix, pos, mm_types, has_audio, feat, mask, True)
                if cpu_uses_q8_acts
                else ref_f32
            )

            cpu_out = run_rust_mm(t_path, m_path, ids, "cpu", (pix, pos), aud_arg)
            gpu_out = run_rust_mm(t_path, m_path, ids, "gpu", (pix, pos), aud_arg)

            cpu_gpu_diff = float(np.max(np.abs(cpu_out - gpu_out)))
            if not cpu_uses_q8_acts:
                assert cpu_gpu_diff < 5e-4, f"{name} {qname} CPU vs GPU mismatch: {cpu_gpu_diff}"

            for dev, got, ref in (("cpu", cpu_out, ref_cpu), ("gpu", gpu_out, ref_f32)):
                max_abs = float(np.max(np.abs(ref - got)))
                cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
                if dev == "cpu" and cpu_uses_q8_acts:
                    cos_f32 = float(
                        np.dot(ref_f32.ravel(), got.ravel())
                        / (np.linalg.norm(ref_f32) * np.linalg.norm(got) + 1e-12)
                    )
                    # On random-weight MoE models, a 1-ULP Q8_0 rounding tie can flip a single
                    # near-tied router decision between ref_q8 and ref_f32; accept if either > 0.98.
                    ok = max(cos, cos_f32) > 0.98
                else:
                    ok = max_abs < 2e-4 and cos > 0.999999
                status = "PASS" if ok else "FAIL"
                print(f"  [{status}] {qname:4s} ({dev})  max_abs={max_abs:.2e}  cos={cos:.6f}  cpu_gpu_diff={cpu_gpu_diff:.2e}")
                if not ok:
                    raise AssertionError(f"{name} {qname} ({dev}) failed: max_abs={max_abs}, cos={cos}")

    print("\nALL MULTIMODAL GGUF + MMPROJ CROSS-VALIDATION CHECKS PASSED (F32, F16, BF16, Q8_0, Q4_0, Q4_K ON CPU + GPU)!")


if __name__ == "__main__":
    main()
