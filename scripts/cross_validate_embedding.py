#!/usr/bin/env python3
"""
Cross-validation of `gemma4-rs` against HuggingFace `transformers.EmbeddingGemma2Model`
for `google/embeddinggemma-2` in both SafeTensors and `llama.cpp` GGUF (`gemma-embedding2` + `mmproj`)
formats across F32, F16, BF16, Q8_0, Q4_0 on CPU and GPU.

Covers:
  - Bidirectional full attention & symmetric inclusive sliding-window attention (`|q - k| <= sw`)
  - Projection-only PLE (no `embed_tokens_per_layer`)
  - Final `embedding_projection` (`output.weight`)
  - Multimodal vision (`Gemma4VisionModel` + 4D CHW `v.patch_embd.weight`) & audio (`Gemma4AudioModel` + pre-softplus `per_dim_scale`)
  - `gemma4 embed` CLI (mean pooling + Matryoshka truncation + L2 normalization)
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

LLAMA_CPP_GGUF_PY = Path("/home/elvin/.herd/src/llama.cpp/gguf-py")
if LLAMA_CPP_GGUF_PY.exists():
    sys.path.insert(0, str(LLAMA_CPP_GGUF_PY))

import gguf
from transformers import (
    EmbeddingGemma2Config,
    EmbeddingGemma2Model,
    EmbeddingGemma2TextConfig,
    Gemma4AudioConfig,
    Gemma4VisionConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN = REPO_ROOT / "target" / "release" / "gemma4"
OUT_DIR = REPO_ROOT / "dummy_models" / "embeddinggemma2"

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
VOCAB_SIZE = 512


def maybe_quantize_2d(arr: np.ndarray, qtype: gguf.GGMLQuantizationType) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        return arr, qtype
    if qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
        return gguf.quants.quantize(arr, qtype), qtype
    if arr.shape[-1] % 32 != 0:
        return arr, gguf.GGMLQuantizationType.F32
    return gguf.quants.quantize(arr, qtype), qtype


def build_tiny_embedding_gemma2() -> EmbeddingGemma2Model:
    # sliding_window=3 (inclusive radius) with seq_len >= 12 ensures symmetric SWA boundaries are exercised!
    cfg = EmbeddingGemma2Config(
        text_config=EmbeddingGemma2TextConfig(
            vocab_size=VOCAB_SIZE,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            global_head_dim=128,
            num_global_key_value_heads=1,
            sliding_window=3,
            sliding_window_pattern=2,
            hidden_size_per_layer_input=64,
            embedding_dim=128,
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
    torch.manual_seed(9001)
    m = EmbeddingGemma2Model(cfg).eval()
    g = torch.Generator().manual_seed(9002)
    with torch.no_grad():
        for pname, p in m.named_parameters():
            if "norm" in pname:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.04 * torch.randn(p.shape, generator=g))
        for bname, b in m.named_buffers():
            if bname.endswith("layer_scalar"):
                b.copy_(torch.tensor([0.9 + 0.2 * torch.rand(1, generator=g).item()]))
            elif bname.endswith("input_min") or bname.endswith("output_min"):
                b.fill_(-5.0)
            elif bname.endswith("input_max") or bname.endswith("output_max"):
                b.fill_(5.0)
    return m


def write_dummy_tokenizer(model_dir: Path) -> None:
    vocab = {"<pad>": PAD_ID, "<eos>": EOS_ID, "<bos>": BOS_ID, "<unk>": 3}
    for i in range(4, VOCAB_SIZE):
        vocab[f"tok_{i}"] = i
    vocab["<|image>"] = BOI_ID
    vocab["<image|>"] = EOI_ID
    vocab["<|image|>"] = IMAGE_ID
    vocab["<|audio>"] = BOA_ID
    vocab["<audio|>"] = EOA_ID
    vocab["<|audio|>"] = AUDIO_ID
    vocab["<|video|>"] = VIDEO_ID
    tok_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": PAD_ID, "content": "<pad>", "special": True},
            {"id": EOS_ID, "content": "<eos>", "special": True},
            {"id": BOS_ID, "content": "<bos>", "special": True},
            {"id": BOI_ID, "content": "<|image>", "special": True},
            {"id": EOI_ID, "content": "<image|>", "special": True},
            {"id": IMAGE_ID, "content": "<|image|>", "special": True},
            {"id": BOA_ID, "content": "<|audio>", "special": True},
            {"id": EOA_ID, "content": "<audio|>", "special": True},
            {"id": AUDIO_ID, "content": "<|audio|>", "special": True},
            {"id": VIDEO_ID, "content": "<|video|>", "special": True},
        ],
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json))


def export_embedding_gguf(model: EmbeddingGemma2Model, out_path: Path, qtype: gguf.GGMLQuantizationType) -> None:
    cfg = model.config.text_config
    w = gguf.GGUFWriter(str(out_path), arch="gemma-embedding2")
    w.add_name("embeddinggemma-2-dummy")
    w.add_block_count(cfg.num_hidden_layers)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_embedding_length_out(cfg.embedding_dim)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(cfg.num_attention_heads)

    swa_kv = cfg.per_layer_config[0].num_key_value_heads
    swa_hd = cfg.per_layer_config[0].head_dim
    full_kv = cfg.per_layer_config[1].num_key_value_heads
    full_hd = cfg.per_layer_config[1].head_dim
    w.add_head_count_kv([cfg.per_layer_config[i].num_key_value_heads for i in range(cfg.num_hidden_layers)])
    w.add_key_length(full_hd)
    w.add_value_length(full_hd)
    w.add_key_length_swa(swa_hd)
    w.add_value_length_swa(swa_hd)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    # Match llama.cpp conversion/gemma.py: GGUF stores 2 * hf_sliding_window
    w.add_sliding_window(2 * cfg.sliding_window)
    w.add_sliding_window_pattern([lt == "sliding_attention" for lt in cfg.layer_types])
    w.add_rope_freq_base(float(cfg.rope_parameters["full_attention"]["rope_theta"]))
    w.add_rope_freq_base_swa(float(cfg.rope_parameters["sliding_attention"]["rope_theta"]))
    w.add_embedding_length_per_layer_input(cfg.hidden_size_per_layer_input)
    w.add_causal_attention(False)

    tokens = ["<pad>", "<eos>", "<bos>", "<unk>"] + [f"tok_{i}" for i in range(4, VOCAB_SIZE)]
    tokens[BOI_ID] = "<|image>"
    tokens[EOI_ID] = "<image|>"
    tokens[IMAGE_ID] = "<|image|>"
    tokens[BOA_ID] = "<|audio>"
    tokens[EOA_ID] = "<audio|>"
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

    lm = model.language_model
    add_q("token_embd.weight", lm.embed_tokens.weight)
    add_q("per_layer_model_proj.weight", lm.ple.per_layer_model_projection.weight)
    w.add_tensor("per_layer_proj_norm.weight", lm.ple.per_layer_projection_norm.weight.detach().float().numpy())
    w.add_tensor("output_norm.weight", lm.norm.weight.detach().float().numpy())
    add_q("output.weight", lm.embedding_projection.weight)

    for i, layer in enumerate(lm.layers):
        p = f"blk.{i}"
        w.add_tensor(f"{p}.attn_norm.weight", layer.input_layernorm.weight.detach().float().numpy())
        add_q(f"{p}.attn_q.weight", layer.self_attn.q_proj.weight)
        add_q(f"{p}.attn_k.weight", layer.self_attn.k_proj.weight)
        add_q(f"{p}.attn_v.weight", layer.self_attn.v_proj.weight)
        add_q(f"{p}.attn_output.weight", layer.self_attn.o_proj.weight)
        w.add_tensor(f"{p}.attn_q_norm.weight", layer.self_attn.q_norm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.attn_k_norm.weight", layer.self_attn.k_norm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_attention_norm.weight", layer.post_attention_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.ffn_norm.weight", layer.pre_feedforward_layernorm.weight.detach().float().numpy())
        add_q(f"{p}.ffn_gate.weight", layer.mlp.gate_proj.weight)
        add_q(f"{p}.ffn_up.weight", layer.mlp.up_proj.weight)
        add_q(f"{p}.ffn_down.weight", layer.mlp.down_proj.weight)
        w.add_tensor(f"{p}.post_ffw_norm.weight", layer.post_feedforward_layernorm.weight.detach().float().numpy())
        add_q(f"{p}.inp_gate.weight", layer.ple_block.per_layer_input_gate.weight)
        add_q(f"{p}.proj.weight", layer.ple_block.per_layer_projection.weight)
        w.add_tensor(f"{p}.post_norm.weight", layer.ple_block.post_per_layer_input_norm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.layer_output_scale.weight", layer.layer_scalar.detach().float().numpy())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def export_mmproj_gguf(model: EmbeddingGemma2Model, out_path: Path, qtype: gguf.GGMLQuantizationType) -> None:
    w = gguf.GGUFWriter(str(out_path), arch="clip")
    w.add_name(out_path.stem)

    def add_q(name: str, tensor: torch.Tensor) -> None:
        arr, qt = maybe_quantize_2d(tensor.detach().float().numpy(), qtype)
        w.add_tensor(name, arr, raw_dtype=qt)

    def add_clippable(name: str, mod) -> None:
        add_q(name, mod.linear.weight)
        if mod.use_clipped_linears:
            stem = name[: -len(".weight")]
            w.add_tensor(f"{stem}.input_min", np.array([mod.input_min.item()], dtype=np.float32))
            w.add_tensor(f"{stem}.input_max", np.array([mod.input_max.item()], dtype=np.float32))
            w.add_tensor(f"{stem}.output_min", np.array([mod.output_min.item()], dtype=np.float32))
            w.add_tensor(f"{stem}.output_max", np.array([mod.output_max.item()], dtype=np.float32))

    # Vision Tower (identical to Gemma 4, 4D CHW patch_embd)
    vc = model.config.vision_config
    vt = model.vision_tower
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

    pe_w = vt.patch_embedder.input_proj.weight.detach().float()
    pe_chw = pe_w.reshape(pe_w.shape[0], vc.patch_size, vc.patch_size, 3).permute(0, 3, 1, 2).contiguous().numpy()
    if qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
        w.add_tensor("v.patch_embd.weight", gguf.quants.quantize(pe_chw, qtype), raw_dtype=qtype)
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
    add_q("mm.input_projection.weight", model.embed_vision.embedding_projection.weight)

    # Audio Tower (identical to Gemma 4, pre-softplus per_dim_scale)
    ac = model.config.audio_config
    at = model.audio_tower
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
        w.add_tensor(
            f"{lp}.per_dim_scale.weight",
            torch.nn.functional.softplus(layer.self_attn.per_dim_scale.detach().float()).numpy(),
        )
        w.add_tensor(f"{lp}.attn_post_norm.weight", layer.norm_post_attn.weight.detach().float().numpy())
        w.add_tensor(f"{lp}.conv_norm.weight", layer.lconv1d.pre_layer_norm.weight.detach().float().numpy())
        add_clippable(f"{lp}.conv_pw1.weight", layer.lconv1d.linear_start)
        dw = layer.lconv1d.depthwise_conv1d.weight.detach().float()
        w.add_tensor(f"{lp}.conv_dw.weight", dw.reshape(dw.shape[0], dw.shape[2]).numpy())
        w.add_tensor(f"{lp}.norm_conv.weight", layer.lconv1d.conv_norm.weight.detach().float().numpy())
        add_clippable(f"{lp}.conv_pw2.weight", layer.lconv1d.linear_end)
        w.add_tensor(f"{lp}.ffn_norm_1.weight", layer.feed_forward2.pre_layer_norm.weight.detach().float().numpy())
        add_clippable(f"{lp}.ffn_up_1.weight", layer.feed_forward2.ffw_layer_1)
        add_clippable(f"{lp}.ffn_down_1.weight", layer.feed_forward2.ffw_layer_2)
        w.add_tensor(f"{lp}.ffn_post_norm_1.weight", layer.feed_forward2.post_layer_norm.weight.detach().float().numpy())
        w.add_tensor(f"{lp}.ln2.weight", layer.norm_out.weight.detach().float().numpy())
    add_q("a.pre_encode.out.weight", at.output_proj.weight)
    w.add_tensor("a.pre_encode.out.bias", at.output_proj.bias.detach().float().numpy())
    add_q("mm.a.input_projection.weight", model.embed_audio.embedding_projection.weight)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def quantize_model_in_place(model: EmbeddingGemma2Model, qtype: gguf.GGMLQuantizationType) -> EmbeddingGemma2Model:
    qmodel = copy.deepcopy(model).eval()
    if qtype == gguf.GGMLQuantizationType.F32:
        return qmodel
    with torch.no_grad():
        for name, param in qmodel.named_parameters():
            if param.ndim < 2:
                continue
            if any(skip in name for skip in ("position_embedding_table", ".conv.", "depthwise_conv1d", "norm")):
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
    return qmodel


def run_rust_verify(
    model_path: Path,
    mmproj_path: Path | None,
    input_ids: list[int],
    device: str,
    embedding_dim: int,
    image_data: tuple[np.ndarray, np.ndarray] | None = None,
    audio_data: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        out_bin = td_p / "out.bin"
        cmd = [
            str(BIN),
            "verify",
            "--model",
            str(model_path),
            "--input-ids",
            ",".join(str(x) for x in input_ids),
            "--out-logits",
            str(out_bin),
            "--device",
            device,
        ]
        if mmproj_path is not None:
            cmd += ["--mmproj", str(mmproj_path)]
        if image_data is not None:
            pix, pos = image_data
            pix_p = td_p / "pix.bin"
            pos_p = td_p / "pos.bin"
            pix.astype("<f4").tofile(pix_p)
            pos.astype("<i4").tofile(pos_p)
            cmd += ["--image-bin", str(pix_p), "--image-pos-bin", str(pos_p), "--max-patches", str(pix.shape[0])]
        if audio_data is not None:
            feat, mask = audio_data
            aud_p = td_p / "aud.bin"
            msk_p = td_p / "msk.bin"
            feat.astype("<f4").tofile(aud_p)
            mask.astype(np.uint8).tofile(msk_p)
            cmd += [
                "--audio-bin",
                str(aud_p),
                "--audio-mask-bin",
                str(msk_p),
                "--audio-frames",
                str(feat.shape[0]),
                "--audio-bins",
                str(feat.shape[1]),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Rust verify failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
        return np.fromfile(out_bin, dtype="<f4").reshape(len(input_ids), embedding_dim)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = build_tiny_embedding_gemma2()
    emb_dim = model.config.text_config.embedding_dim

    rng = np.random.default_rng(2026)
    pix = np.zeros((20, 3 * 8 * 8), dtype=np.float32)
    pix[:16] = rng.uniform(0.0, 1.0, size=(16, 3 * 8 * 8)).astype(np.float32)
    pos = np.full((20, 2), -1, dtype=np.int32)
    for y in range(4):
        for x in range(4):
            pos[y * 4 + x] = [x, y]

    feat = np.zeros((24, 16), dtype=np.float32)
    mask = np.zeros((24,), dtype=bool)
    feat[:20] = rng.normal(0.0, 1.0, size=(20, 16)).astype(np.float32)
    mask[:20] = True

    # 1. SafeTensors cross-validation (text, vision+text, audio+text, image+audio+text)
    st_dir = OUT_DIR / "safetensors"
    st_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(st_dir, safe_serialization=True)
    write_dummy_tokenizer(st_dir)

    print("=== Cross-validating EmbeddingGemma2 SafeTensors (CPU + GPU) ===")
    cases = [
        ("text_only (12 tok > 2*sw+1)", [BOS_ID, 5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53], None, None),
        ("vision + text", [BOS_ID, 9, BOI_ID] + [IMAGE_ID] * 4 + [EOI_ID, 15, 25, 35, 45], (pix, pos), None),
        ("audio + text", [BOS_ID, 7, BOA_ID] + [AUDIO_ID] * 5 + [EOA_ID, 19, 29, 39], None, (feat, mask)),
        (
            "image + audio + text",
            [BOS_ID, 9, BOI_ID] + [IMAGE_ID] * 4 + [EOI_ID, 20, BOA_ID] + [AUDIO_ID] * 5 + [EOA_ID, 35],
            (pix, pos),
            (feat, mask),
        ),
    ]
    for label, ids, img_arg, aud_arg in cases:
        with torch.no_grad():
            kw = dict(input_ids=torch.tensor([ids]))
            if img_arg is not None:
                kw["pixel_values"] = torch.from_numpy(img_arg[0]).unsqueeze(0)
                kw["image_position_ids"] = torch.from_numpy(img_arg[1]).long().unsqueeze(0)
            if aud_arg is not None:
                kw["input_features"] = torch.from_numpy(aud_arg[0]).unsqueeze(0)
                kw["input_features_mask"] = torch.from_numpy(aud_arg[1]).unsqueeze(0)
            ref = model(**kw).last_hidden_state[0].numpy()

        for dev in ("cpu", "gpu"):
            got = run_rust_verify(st_dir, None, ids, dev, emb_dim, img_arg, aud_arg)
            max_abs = float(np.max(np.abs(ref - got)))
            cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
            assert max_abs < 2e-4 and cos > 0.999999, f"SafeTensors {label} ({dev}) failed: max_abs={max_abs}, cos={cos}"
            print(f"  [PASS] {label:28s} ({dev})  max_abs={max_abs:.2e}  cos={cos:.6f}")

    # 2. GGUF (`gemma-embedding2` + `mmproj`) cross-validation across F32, F16, BF16, Q8_0, Q4_0
    print("\n=== Cross-validating EmbeddingGemma2 GGUF + mmproj (img+aud+txt, CPU + GPU) ===")
    mm_ids = cases[-1][1]
    qformats = [
        ("F32", gguf.GGMLQuantizationType.F32),
        ("F16", gguf.GGMLQuantizationType.F16),
        ("BF16", gguf.GGMLQuantizationType.BF16),
        ("Q8_0", gguf.GGMLQuantizationType.Q8_0),
        ("Q4_0", gguf.GGMLQuantizationType.Q4_0),
    ]
    for qname, qtype in qformats:
        t_path = OUT_DIR / f"embeddinggemma2-{qname}.gguf"
        m_path = OUT_DIR / f"embeddinggemma2-mmproj-{qname}.gguf"
        export_embedding_gguf(model, t_path, qtype)
        export_mmproj_gguf(model, m_path, qtype)

        qmodel = quantize_model_in_place(model, qtype)
        with torch.no_grad():
            ref_f32 = qmodel(
                input_ids=torch.tensor([mm_ids]),
                pixel_values=torch.from_numpy(pix).unsqueeze(0),
                image_position_ids=torch.from_numpy(pos).long().unsqueeze(0),
                input_features=torch.from_numpy(feat).unsqueeze(0),
                input_features_mask=torch.from_numpy(mask).unsqueeze(0),
            ).last_hidden_state[0].numpy()

        def _q8_act(x: torch.Tensor) -> torch.Tensor:
            orig = x.shape
            if orig[-1] % 32 != 0:
                return x
            x2 = x.reshape(-1, orig[-1] // 32, 32)
            amax = x2.abs().amax(dim=-1, keepdim=True)
            d = amax / 127.0
            id_ = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
            return (torch.round(x2 * id_).clamp(-127, 127) * d).reshape(orig)

        if qname in ("Q8_0", "Q4_0"):
            hooks = []
            for mname, mod in qmodel.named_modules():
                if isinstance(mod, torch.nn.Linear) and "patch_embedder.input_proj" not in mname:
                    hooks.append(mod.register_forward_pre_hook(lambda m, inp: (_q8_act(inp[0]),) + inp[1:]))
            try:
                with torch.no_grad():
                    ref_cpu = qmodel(
                        input_ids=torch.tensor([mm_ids]),
                        pixel_values=torch.from_numpy(pix).unsqueeze(0),
                        image_position_ids=torch.from_numpy(pos).long().unsqueeze(0),
                        input_features=torch.from_numpy(feat).unsqueeze(0),
                        input_features_mask=torch.from_numpy(mask).unsqueeze(0),
                    ).last_hidden_state[0].numpy()
            finally:
                for h in hooks:
                    h.remove()
        else:
            ref_cpu = ref_f32

        for dev, ref in (("cpu", ref_cpu), ("gpu", ref_f32)):
            got = run_rust_verify(t_path, m_path, mm_ids, dev, emb_dim, (pix, pos), (feat, mask))
            max_abs = float(np.max(np.abs(ref - got)))
            cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
            if dev == "cpu" and qname in ("Q8_0", "Q4_0"):
                ok = cos > 0.99
            else:
                ok = max_abs < 2e-4 and cos > 0.999999
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {qname:4s} ({dev})  max_abs={max_abs:.2e}  cos={cos:.6f}")
            if not ok:
                raise AssertionError(f"GGUF {qname} ({dev}) failed: max_abs={max_abs}, cos={cos}")

    # 3. End-to-end `gemma4 embed` CLI (mean pooling + Matryoshka --dim 64 + L2 normalization)
    print("\n=== Cross-validating `gemma4 embed` CLI (Matryoshka --dim 64 + L2 norm) ===")
    res = subprocess.run(
        [str(BIN), "embed", "--model", str(st_dir), "--prompt", "tok_5", "--dim", "64", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(res.stdout)
    rust_emb = np.array(parsed["embedding"], dtype=np.float32)
    assert parsed["dimensions"] == 64 and rust_emb.shape == (64,)
    assert abs(float(np.linalg.norm(rust_emb)) - 1.0) < 1e-5

    # Compare against PyTorch mean-pool -> truncate(64) -> L2-norm on [BOS_ID, 5]
    with torch.no_grad():
        lhs = model(input_ids=torch.tensor([[BOS_ID, 5]])).last_hidden_state[0].numpy()
    pt_emb = lhs.mean(axis=0)[:64]
    pt_emb = pt_emb / np.linalg.norm(pt_emb)
    cli_diff = float(np.max(np.abs(rust_emb - pt_emb)))
    assert cli_diff < 1e-4, f"CLI embed mismatch: {cli_diff}"
    print(f"  [PASS] gemma4 embed --dim 64 (L2-normed)  max_abs={cli_diff:.2e}  norm={np.linalg.norm(rust_emb):.6f}")

    print("\nALL EMBEDDINGGEMMA 2 CROSS-VALIDATION CHECKS PASSED (SAFETENSORS + GGUF + MMPROJ + CLI)!")


if __name__ == "__main__":
    main()
