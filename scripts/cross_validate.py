#!/usr/bin/env python3
"""
Create small dummy versions of Gemma 4 E2B, E4B, and 26B-A4B models and
cross-validate our pure-Rust inference engine (both CPU and Vulkan GPU backends)
against the official HuggingFace `transformers` Gemma4ForConditionalGeneration
implementation across text, KV-cached decode, vision, audio, and combined multimodal inputs.
"""

import json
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DUMMY_ROOT = REPO_ROOT / "dummy_models"
RUST_BIN = REPO_ROOT / "target" / "release" / "gemma4"

# Small vocabulary IDs matching Gemma 4 conventions
VOCAB_SIZE = 512
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
EOT_ID = 106
SOT_ID = 105
BOI_ID = 500
EOI_ID = 501
IMAGE_ID = 502
BOA_ID = 503
EOA_ID = 504
AUDIO_ID = 505
VIDEO_ID = 506


def write_dummy_tokenizer(model_dir: Path) -> None:
    """Write a minimal HuggingFace tokenizer.json compatible with our Rust tokenizer."""
    vocab = {
        "<pad>": PAD_ID,
        "<eos>": EOS_ID,
        "<bos>": BOS_ID,
        "<unk>": 3,
    }
    # Printable ASCII characters + common words
    next_id = 4
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?:;'-/\n":
        tok = "▁" if ch == " " else ch
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    for word in [
        "▁hello", "▁world", "▁the", "▁is", "▁a", "▁image", "▁audio",
        "▁describe", "▁this", "▁what", "▁you", "▁see", "▁hear", "user", "model", "system",
    ]:
        if word not in vocab and next_id < 105:
            vocab[word] = next_id
            next_id += 1
    # Byte fallback tokens
    for b in range(256):
        hex_tok = f"<0x{b:02X}>"
        if next_id in (SOT_ID, EOT_ID):
            next_id += 1
        if next_id < 500:
            vocab[hex_tok] = next_id
            next_id += 1

    added_tokens = [
        {"id": PAD_ID, "content": "<pad>", "special": True},
        {"id": EOS_ID, "content": "<eos>", "special": True},
        {"id": BOS_ID, "content": "<bos>", "special": True},
        {"id": SOT_ID, "content": "<start_of_turn>", "special": True},
        {"id": EOT_ID, "content": "<end_of_turn>", "special": True},
        {"id": BOI_ID, "content": "<|boi|>", "special": True},
        {"id": EOI_ID, "content": "<|eoi|>", "special": True},
        {"id": IMAGE_ID, "content": "<|image|>", "special": True},
        {"id": BOA_ID, "content": "<|boa|>", "special": True},
        {"id": EOA_ID, "content": "<|eoa|>", "special": True},
        {"id": AUDIO_ID, "content": "<|audio|>", "special": True},
        {"id": VIDEO_ID, "content": "<|video|>", "special": True},
    ]

    tok_json = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2))


def randomize_non_trivial_buffers(model: torch.nn.Module, seed: int) -> None:
    """Give unit-initialized parameters/buffers realistic non-trivial values so every op is tested."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name or name.endswith(".scale") or "per_expert_scale" in name:
                param.copy_(1.0 + 0.1 * torch.randn(param.shape, generator=g))
            elif "position_embedding_table" in name:
                param.copy_(0.05 * torch.randn(param.shape, generator=g))
            elif "per_dim_scale" in name:
                param.copy_(0.2 * torch.randn(param.shape, generator=g))
            elif "bias" in name:
                param.copy_(0.05 * torch.randn(param.shape, generator=g))
            else:
                param.copy_(0.05 * torch.randn(param.shape, generator=g))

        for name, buf in model.named_buffers():
            if name.endswith("layer_scalar"):
                buf.copy_(torch.tensor([0.85 + 0.3 * torch.rand(1, generator=g).item()]))
            elif name.endswith("std_bias"):
                buf.copy_(0.1 * torch.randn(buf.shape, generator=g))
            elif name.endswith("std_scale"):
                buf.copy_(0.9 + 0.2 * torch.rand(buf.shape, generator=g))
            elif name.endswith("input_min") or name.endswith("output_min"):
                buf.fill_(-5.0)
            elif name.endswith("input_max") or name.endswith("output_max"):
                buf.fill_(5.0)


def build_dummy_configs() -> dict[str, Gemma4Config]:
    # 1. Dummy E2B: Dense + PLE + KV sharing + double_wide_mlp + Vision(clipped) + Audio(clipped)
    e2b_text = Gemma4TextConfig(
        vocab_size=VOCAB_SIZE,
        vocab_size_per_layer_input=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=16,
        num_kv_shared_layers=3,
        use_double_wide_mlp=True,
        sliding_window=8,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        final_logit_softcapping=30.0,
        attention_k_eq_v=False,
        enable_moe_block=False,
        use_bidirectional_attention=None,
        tie_word_embeddings=True,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
    )
    e2b_vision = Gemma4VisionConfig(
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=12,
        patch_size=8,
        pooling_kernel_size=2,
        position_embedding_size=64,
        use_clipped_linears=True,
        standardize=False,
        rope_parameters={"rope_theta": 100.0, "rope_type": "axial"},
    )
    e2b_audio = Gemma4AudioConfig(
        hidden_size=32,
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
        output_proj_dims=64,
    )
    cfg_e2b = Gemma4Config(
        text_config=e2b_text,
        vision_config=e2b_vision,
        audio_config=e2b_audio,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        boa_token_id=BOA_ID,
        eoa_token_index=EOA_ID,
        audio_token_id=AUDIO_ID,
        tie_word_embeddings=True,
    )

    # 2. Dummy E4B: Dense + PLE + KV sharing + non-double-wide MLP + num_kv_heads=2 + Vision + Audio
    e4b_text = Gemma4TextConfig(
        vocab_size=VOCAB_SIZE,
        vocab_size_per_layer_input=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=16,
        num_kv_shared_layers=2,
        use_double_wide_mlp=False,
        sliding_window=8,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        final_logit_softcapping=30.0,
        attention_k_eq_v=False,
        enable_moe_block=False,
        use_bidirectional_attention=None,
        tie_word_embeddings=True,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
    )
    e4b_audio = Gemma4AudioConfig(
        hidden_size=32,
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
        output_proj_dims=64,
    )
    cfg_e4b = Gemma4Config(
        text_config=e4b_text,
        vision_config=e2b_vision,
        audio_config=e4b_audio,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        boa_token_id=BOA_ID,
        eoa_token_index=EOA_ID,
        audio_token_id=AUDIO_ID,
        tie_word_embeddings=True,
    )

    # 3. Dummy 26B-A4B: MoE (8 experts, top-2) + attention_k_eq_v + global_kv_heads=1 + vision bidir + Vision(standardize=True) + no Audio
    moe_text = Gemma4TextConfig(
        vocab_size=VOCAB_SIZE,
        vocab_size_per_layer_input=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        sliding_window=16,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        final_logit_softcapping=30.0,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=32,
        use_bidirectional_attention="vision",
        tie_word_embeddings=True,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
    )
    moe_vision = Gemma4VisionConfig(
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=12,
        patch_size=8,
        pooling_kernel_size=2,
        position_embedding_size=64,
        use_clipped_linears=False,
        standardize=True,
        rope_parameters={"rope_theta": 100.0, "rope_type": "axial"},
    )
    cfg_26b = Gemma4Config(
        text_config=moe_text,
        vision_config=moe_vision,
        audio_config=None,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        boa_token_id=BOA_ID,
        eoa_token_index=EOA_ID,
        audio_token_id=AUDIO_ID,
        tie_word_embeddings=True,
    )

    return {
        "dummy_gemma4_e2b": cfg_e2b,
        "dummy_gemma4_e4b": cfg_e4b,
        "dummy_gemma4_26b_a4b": cfg_26b,
    }


def save_dummy_model(name: str, cfg: Gemma4Config, seed: int) -> tuple[Path, Gemma4ForConditionalGeneration]:
    model_dir = DUMMY_ROOT / name
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = Gemma4ForConditionalGeneration(cfg).eval()
    randomize_non_trivial_buffers(model, seed + 100)
    # Re-tie lm_head to embed_tokens after randomization
    if cfg.tie_word_embeddings:
        model.tie_weights()
    model.save_pretrained(model_dir, safe_serialization=True)
    # Also ensure config.json has default_output_length and global_head_dim / num_global_key_value_heads explicitly
    cfg_path = model_dir / "config.json"
    cfg_dict = json.loads(cfg_path.read_text())
    cfg_dict["eos_token_id"] = [EOS_ID, EOT_ID]
    cfg_dict["text_config"]["global_head_dim"] = 32
    if name == "dummy_gemma4_26b_a4b":
        cfg_dict["text_config"]["num_global_key_value_heads"] = 1
    if cfg_dict.get("vision_config") is not None:
        cfg_dict["vision_config"]["default_output_length"] = 4
    cfg_path.write_text(json.dumps(cfg_dict, indent=2))
    write_dummy_tokenizer(model_dir)
    return model_dir, model


def run_rust_verify(
    model_dir: Path,
    input_ids: list[int],
    device: str,
    image_data: tuple[np.ndarray, np.ndarray] | None = None,
    audio_data: tuple[np.ndarray, np.ndarray] | None = None,
    decode_steps: int = 0,
) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_path = td_path / "logits.bin"
        cmd = [
            str(RUST_BIN),
            "verify",
            "--model", str(model_dir),
            "--input-ids", ",".join(str(x) for x in input_ids),
            "--device", device,
            "--out-logits", str(out_path),
            "--decode-steps", str(decode_steps),
        ]
        if image_data is not None:
            pix, pos = image_data
            p_bin = td_path / "pix.bin"
            pos_bin = td_path / "pos.bin"
            pix.astype(np.float32).tofile(p_bin)
            pos.astype(np.int32).tofile(pos_bin)
            cmd += [
                "--image-bin", str(p_bin),
                "--image-pos-bin", str(pos_bin),
                "--max-patches", str(pix.shape[0]),
            ]
        if audio_data is not None:
            feat, mask = audio_data
            a_bin = td_path / "aud.bin"
            m_bin = td_path / "mask.bin"
            feat.astype(np.float32).tofile(a_bin)
            mask.astype(np.uint8).tofile(m_bin)
            cmd += [
                "--audio-bin", str(a_bin),
                "--audio-mask-bin", str(m_bin),
                "--audio-frames", str(feat.shape[0]),
                "--audio-bins", str(feat.shape[1]),
            ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print("RUST STDERR:\n", proc.stderr)
            raise RuntimeError(f"Rust verify failed for {model_dir.name} ({device})")
        return np.fromfile(out_path, dtype=np.float32)


def make_dummy_image(patch_size: int = 8, grid_w: int = 4, grid_h: int = 4, pad_patches: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Create deterministic patchified image [max_patches, 3*patch_size^2] + position_ids [max_patches, 2]."""
    rng = np.random.default_rng(123)
    real_patches = grid_w * grid_h
    max_patches = real_patches + pad_patches
    patch_dim = 3 * patch_size * patch_size
    pix = np.zeros((max_patches, patch_dim), dtype=np.float32)
    pix[:real_patches] = rng.uniform(0.0, 1.0, size=(real_patches, patch_dim)).astype(np.float32)
    pos = np.full((max_patches, 2), -1, dtype=np.int32)
    idx = 0
    for y in range(grid_h):
        for x in range(grid_w):
            pos[idx] = [x, y]
            idx += 1
    num_soft = real_patches // (2 * 2)  # pooling_kernel_size=2
    return pix, pos, num_soft


def make_dummy_audio(num_frames: int = 24, valid_frames: int = 20, mel_bins: int = 16) -> tuple[np.ndarray, np.ndarray, int]:
    """Create deterministic mel features [num_frames, mel_bins] + boolean mask [num_frames]."""
    rng = np.random.default_rng(456)
    feat = np.zeros((num_frames, mel_bins), dtype=np.float32)
    mask = np.zeros((num_frames,), dtype=bool)
    feat[:valid_frames] = rng.normal(0.0, 1.0, size=(valid_frames, mel_bins)).astype(np.float32)
    mask[:valid_frames] = True
    # Simulate two stride-2 convs on mask
    m = mask.copy()
    for _ in range(2):
        t_out = (len(m) + 2 - 3) // 2 + 1
        m = m[::2][:t_out]
    return feat, mask, int(m.sum())


def assert_close(label: str, ref: np.ndarray, got: np.ndarray, tol: float = 1e-4) -> None:
    ref_flat = ref.reshape(-1)
    got_flat = got.reshape(-1)
    assert ref_flat.shape == got_flat.shape, f"{label}: shape mismatch {ref_flat.shape} vs {got_flat.shape}"
    max_abs = float(np.max(np.abs(ref_flat - got_flat)))
    mean_abs = float(np.mean(np.abs(ref_flat - got_flat)))
    status = "PASS" if max_abs < tol else "FAIL"
    print(f"  [{status}] {label:48s} max_abs={max_abs:.2e}  mean_abs={mean_abs:.2e}")
    if max_abs >= tol:
        raise AssertionError(f"{label} exceeded tolerance {tol}: max_abs={max_abs}")


def cross_validate_model(name: str, model_dir: Path, model: Gemma4ForConditionalGeneration, devices: list[str]) -> None:
    print(f"\n=== Cross-validating {name} ===")
    cfg = model.config

    # 1. Text-only prefill (all logits)
    text_ids = [BOS_ID, 10, 25, 42, 7, 19, 33, 5, 11, 29]
    with torch.no_grad():
        ref_text = model(input_ids=torch.tensor([text_ids])).logits[0].numpy()

    for dev in devices:
        got = run_rust_verify(model_dir, text_ids, dev)
        assert_close(f"text prefill ({dev})", ref_text, got)

    # 2. Text KV-cache autoregressive decode (prefill + 4 steps)
    decode_steps = 4
    with torch.no_grad():
        out = model(input_ids=torch.tensor([text_ids]), use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
        ref_steps = [logits.numpy().copy()]
        for _ in range(decode_steps):
            next_id = int(torch.argmax(logits).item())
            out = model(input_ids=torch.tensor([[next_id]]), past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
            ref_steps.append(logits.numpy().copy())
        ref_decode = np.concatenate(ref_steps, axis=0)

    for dev in devices:
        got = run_rust_verify(model_dir, text_ids, dev, decode_steps=decode_steps)
        assert_close(f"text KV-cache decode x{decode_steps} ({dev})", ref_decode, got)

    # 3. Vision + Text multimodal
    pix, pos, num_img = make_dummy_image(patch_size=8, grid_w=4, grid_h=4, pad_patches=4)
    vis_ids = [BOS_ID, 12, BOI_ID] + [IMAGE_ID] * num_img + [EOI_ID, 18, 22]
    mm_types = [0 if t != IMAGE_ID else 1 for t in vis_ids]
    with torch.no_grad():
        ref_vis = model(
            input_ids=torch.tensor([vis_ids]),
            pixel_values=torch.from_numpy(pix).unsqueeze(0),
            image_position_ids=torch.from_numpy(pos).long().unsqueeze(0),
            mm_token_type_ids=torch.tensor([mm_types]),
        ).logits[0].numpy()

    for dev in devices:
        got = run_rust_verify(model_dir, vis_ids, dev, image_data=(pix, pos))
        assert_close(f"vision + text ({dev})", ref_vis, got)

    # 4. Audio + Text multimodal (for E2B and E4B)
    if cfg.audio_config is not None:
        feat, mask, num_aud = make_dummy_audio(num_frames=24, valid_frames=20, mel_bins=16)
        aud_ids = [BOS_ID, 14, BOA_ID] + [AUDIO_ID] * num_aud + [EOA_ID, 31, 44]
        with torch.no_grad():
            ref_aud = model(
                input_ids=torch.tensor([aud_ids]),
                input_features=torch.from_numpy(feat).unsqueeze(0),
                input_features_mask=torch.from_numpy(mask).unsqueeze(0),
            ).logits[0].numpy()

        for dev in devices:
            got = run_rust_verify(model_dir, aud_ids, dev, audio_data=(feat, mask))
            assert_close(f"audio + text ({dev})", ref_aud, got)

        # 5. Combined Image + Audio + Text in a single prompt!
        both_ids = (
            [BOS_ID, 9, BOI_ID]
            + [IMAGE_ID] * num_img
            + [EOI_ID, 20, BOA_ID]
            + [AUDIO_ID] * num_aud
            + [EOA_ID, 35]
        )
        both_mm = [1 if t == IMAGE_ID else 0 for t in both_ids]
        with torch.no_grad():
            ref_both = model(
                input_ids=torch.tensor([both_ids]),
                pixel_values=torch.from_numpy(pix).unsqueeze(0),
                image_position_ids=torch.from_numpy(pos).long().unsqueeze(0),
                input_features=torch.from_numpy(feat).unsqueeze(0),
                input_features_mask=torch.from_numpy(mask).unsqueeze(0),
                mm_token_type_ids=torch.tensor([both_mm]),
            ).logits[0].numpy()

        for dev in devices:
            got = run_rust_verify(
                model_dir, both_ids, dev, image_data=(pix, pos), audio_data=(feat, mask)
            )
            assert_close(f"image + audio + text ({dev})", ref_both, got)


def main() -> None:
    if not RUST_BIN.exists():
        print(f"Building {RUST_BIN}...")
        subprocess.run(["cargo", "build", "--release"], cwd=REPO_ROOT, check=True)

    devices = ["cpu", "gpu"]
    configs = build_dummy_configs()
    for idx, (name, cfg) in enumerate(configs.items()):
        model_dir, model = save_dummy_model(name, cfg, seed=1000 + idx * 17)
        cross_validate_model(name, model_dir, model, devices)

    print("\nALL CROSS-VALIDATION CHECKS PASSED (CPU + VULKAN GPU, TEXT + VISION + AUDIO)!")


if __name__ == "__main__":
    main()
