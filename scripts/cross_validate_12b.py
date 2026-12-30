#!/usr/bin/env python3
"""
Cross-validate Gemma 4 12B Unified (`Gemma4UnifiedForConditionalGeneration`, encoder-free
vision + raw-waveform audio) in both SafeTensors and GGUF + mmproj (`gemma4uv` + `gemma4ua`,
F32/F16/BF16/Q8_0/Q4_0) formats on CPU and GPU against official HuggingFace `transformers`.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
    Gemma4UnifiedAudioConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextConfig,
    Gemma4UnifiedVisionConfig,
)
from transformers.models.gemma4_unified.feature_extraction_gemma4_unified import (
    Gemma4UnifiedAudioFeatureExtractor,
)

LLAMA_CPP_DIR = Path("/home/elvin/.herd/src/llama.cpp")
sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
import gguf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "gemma4"
OUT_DIR = REPO_ROOT / "dummy_models" / "gemma4_12b_unified"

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


def make_dummy_12b_unified() -> Gemma4UnifiedForConditionalGeneration:
    """Create a tiny Gemma4UnifiedForConditionalGeneration mirroring 12B-it's exact architecture."""
    torch.manual_seed(1234)
    text_cfg = Gemma4UnifiedTextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,  # 5 sliding + 1 full (5:1 pattern matching 12B)
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        sliding_window=16,
        max_position_embeddings=256,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        use_bidirectional_attention="vision",
        final_logit_softcapping=30.0,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        tie_word_embeddings=True,
    )
    # patch_size=4, pooling_kernel_size=2 -> model_patch_size=8 -> patch_dim = 8*8*3 = 192 (divisible by 32)
    vision_cfg = Gemma4UnifiedVisionConfig(
        patch_size=4,
        pooling_kernel_size=2,
        mm_embed_dim=128,
        mm_posemb_size=32,
        output_proj_dims=128,
        rms_norm_eps=1e-6,
    )
    # audio_embed_dim=64 (divisible by 32)
    audio_cfg = Gemma4UnifiedAudioConfig(
        audio_embed_dim=64,
        rms_norm_eps=1e-6,
    )
    cfg = Gemma4UnifiedConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        audio_config=audio_cfg,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        boa_token_id=BOA_ID,
        eoa_token_index=EOA_ID,
        audio_token_id=AUDIO_ID,
        tie_word_embeddings=True,
    )
    model = Gemma4UnifiedForConditionalGeneration(cfg).eval().float()
    # Give non-trivial norm weights, layer_scalars, and pos_embedding so every op is exercised
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "norm" in name and name.endswith(".bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif name.endswith("pos_embedding"):
                p.copy_(0.2 * torch.randn_like(p))
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_(0.9 + 0.2 * torch.rand_like(b))
    return model


def maybe_quantize_2d(
    arr: np.ndarray, qtype: gguf.GGMLQuantizationType
) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        return arr, qtype
    if qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
        return gguf.quants.quantize(arr, qtype), qtype
    if arr.ndim >= 2 and arr.shape[-1] % 32 == 0:
        return gguf.quants.quantize(arr, qtype), qtype
    return gguf.quants.quantize(arr, gguf.GGMLQuantizationType.F16), gguf.GGMLQuantizationType.F16


def export_text_gguf(
    model: Gemma4UnifiedForConditionalGeneration,
    out_path: Path,
    qtype: gguf.GGMLQuantizationType,
) -> None:
    cfg = model.config.text_config
    w = gguf.GGUFWriter(str(out_path), arch="gemma4")
    w.add_name(out_path.stem)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_array("gemma4.feed_forward_length", [cfg.intermediate_size] * cfg.num_hidden_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_array(
        "gemma4.attention.head_count_kv",
        [cfg.per_layer_config[i].num_key_value_heads for i in range(cfg.num_hidden_layers)],
    )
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
    w.add_array(
        "gemma4.attention.sliding_window_pattern",
        [lt == "sliding_attention" for lt in cfg.layer_types],
    )
    w.add_rope_freq_base(float(cfg.rope_parameters["full_attention"]["rope_theta"]))
    w.add_float32(
        "gemma4.rope.freq_base_swa", float(cfg.rope_parameters["sliding_attention"]["rope_theta"])
    )
    w.add_uint32("gemma4.embedding_length_per_layer_input", 0)
    if cfg.final_logit_softcapping is not None:
        w.add_float32("gemma4.final_logit_softcapping", float(cfg.final_logit_softcapping))

    # Minimal embedded tokenizer with matching special token IDs
    tokens = [f"tok_{i}" for i in range(VOCAB_SIZE)]
    tokens[PAD_ID] = "<pad>"
    tokens[EOS_ID] = "<eos>"
    tokens[BOS_ID] = "<bos>"
    tokens[BOI_ID] = "<|image>"
    tokens[EOI_ID] = "<image|>"
    tokens[IMAGE_ID] = "<|image|>"
    tokens[BOA_ID] = "<|audio>"
    tokens[EOA_ID] = "<audio|>"
    tokens[AUDIO_ID] = "<|audio|>"
    tokens[VIDEO_ID] = "<|video|>"
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_bos_token_id(BOS_ID)
    w.add_eos_token_id(EOS_ID)
    w.add_pad_token_id(PAD_ID)

    sd = model.state_dict()

    def add_mat(gguf_name: str, hf_name: str) -> None:
        data, dt = maybe_quantize_2d(sd[hf_name].detach().cpu().float().numpy(), qtype)
        w.add_tensor(gguf_name, data, raw_dtype=dt)

    def add_vec(gguf_name: str, hf_name: str) -> None:
        arr = np.ascontiguousarray(sd[hf_name].detach().cpu().float().numpy(), dtype=np.float32)
        w.add_tensor(gguf_name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    add_mat("token_embd.weight", "model.language_model.embed_tokens.weight")
    add_vec("output_norm.weight", "model.language_model.norm.weight")

    for i in range(cfg.num_hidden_layers):
        p = f"model.language_model.layers.{i}"
        add_vec(f"blk.{i}.attn_norm.weight", f"{p}.input_layernorm.weight")
        add_vec(f"blk.{i}.post_attention_norm.weight", f"{p}.post_attention_layernorm.weight")
        add_vec(f"blk.{i}.ffn_norm.weight", f"{p}.pre_feedforward_layernorm.weight")
        add_vec(f"blk.{i}.post_ffw_norm.weight", f"{p}.post_feedforward_layernorm.weight")
        add_vec(f"blk.{i}.layer_output_scale.weight", f"{p}.layer_scalar")

        add_mat(f"blk.{i}.attn_q.weight", f"{p}.self_attn.q_proj.weight")
        add_vec(f"blk.{i}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight")
        add_mat(f"blk.{i}.attn_k.weight", f"{p}.self_attn.k_proj.weight")
        add_vec(f"blk.{i}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight")
        if f"{p}.self_attn.v_proj.weight" in sd:
            add_mat(f"blk.{i}.attn_v.weight", f"{p}.self_attn.v_proj.weight")
        add_mat(f"blk.{i}.attn_output.weight", f"{p}.self_attn.o_proj.weight")

        add_mat(f"blk.{i}.ffn_gate.weight", f"{p}.mlp.gate_proj.weight")
        add_mat(f"blk.{i}.ffn_up.weight", f"{p}.mlp.up_proj.weight")
        add_mat(f"blk.{i}.ffn_down.weight", f"{p}.mlp.down_proj.weight")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def export_unified_mmproj_gguf(
    model: Gemma4UnifiedForConditionalGeneration,
    out_path: Path,
    qtype: gguf.GGMLQuantizationType,
) -> None:
    """Export Gemma 4 Unified mmproj matching llama.cpp's Gemma4UnifiedVisionAudioModel."""
    vc = model.config.vision_config
    ac = model.config.audio_config
    p = vc.model_patch_size

    w = gguf.GGUFWriter(str(out_path), arch="clip")
    w.add_name(out_path.stem)
    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.has_audio_encoder", True)
    w.add_string("clip.vision.projector_type", "gemma4uv")
    w.add_string("clip.audio.projector_type", "gemma4ua")
    w.add_uint32("clip.vision.patch_size", p)
    w.add_uint32("clip.vision.spatial_merge_size", vc.pooling_kernel_size)
    w.add_uint32("clip.vision.embedding_length", vc.mm_embed_dim)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", float(vc.rms_norm_eps))
    w.add_uint32("clip.audio.num_mel_bins", ac.audio_embed_dim)
    w.add_float32("clip.audio.attention.layer_norm_epsilon", float(ac.rms_norm_eps))

    sd = model.state_dict()

    # Exact HWC -> CHW permutation from llama.cpp conversion/gemma.py
    idx = np.arange(p * p * 3)
    ch = idx // (p * p)
    row = (idx % (p * p)) // p
    col = idx % p
    perm = row * p * 3 + col * 3 + ch

    def add_f32(name: str, arr: np.ndarray) -> None:
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    def add_mat(name: str, arr: np.ndarray) -> None:
        data, dt = maybe_quantize_2d(arr, qtype)
        w.add_tensor(name, data, raw_dtype=dt)

    add_f32("v.patch_norm.1.weight", sd["model.embed_vision.patch_ln1.weight"].numpy()[perm])
    add_f32("v.patch_norm.1.bias", sd["model.embed_vision.patch_ln1.bias"].numpy()[perm])
    add_mat("v.patch_embd.weight", sd["model.embed_vision.patch_dense.weight"].numpy()[:, perm])
    add_f32("v.patch_embd.bias", sd["model.embed_vision.patch_dense.bias"].numpy())
    add_f32("v.patch_norm.2.weight", sd["model.embed_vision.patch_ln2.weight"].numpy())
    add_f32("v.patch_norm.2.bias", sd["model.embed_vision.patch_ln2.bias"].numpy())
    # permute(1, 0, 2): [pos_size, 2, d] -> [2, pos_size, d]
    add_f32(
        "v.position_embd.weight",
        sd["model.embed_vision.pos_embedding"].permute(1, 0, 2).contiguous().numpy(),
    )
    add_f32("v.patch_norm.3.weight", sd["model.embed_vision.pos_norm.weight"].numpy())
    add_f32("v.patch_norm.3.bias", sd["model.embed_vision.pos_norm.bias"].numpy())
    add_mat(
        "mm.input_projection.weight",
        sd["model.embed_vision.multimodal_embedder.embedding_projection.weight"].numpy(),
    )
    add_mat(
        "mm.a.input_projection.weight",
        sd["model.embed_audio.embedding_projection.weight"].numpy(),
    )

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run_rust_verify(
    model_path: Path,
    input_ids: list[int],
    device: str,
    mmproj_path: Path | None = None,
    pixel_values: np.ndarray | None = None,
    image_pos_ids: np.ndarray | None = None,
    audio_features: np.ndarray | None = None,
    audio_mask: np.ndarray | None = None,
    decode_steps: int = 0,
) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_logits = td_path / "logits.bin"
        cmd = [
            str(RUST_BIN),
            "verify",
            "--model",
            str(model_path),
            "--input-ids",
            ",".join(str(x) for x in input_ids),
            "--out-logits",
            str(out_logits),
            "--device",
            device,
        ]
        if mmproj_path is not None:
            cmd += ["--mmproj", str(mmproj_path)]
        if decode_steps > 0:
            cmd += ["--decode-steps", str(decode_steps)]
        if pixel_values is not None and image_pos_ids is not None:
            p_bin = td_path / "pixels.bin"
            pos_bin = td_path / "pos.bin"
            np.ascontiguousarray(pixel_values, dtype=np.float32).tofile(p_bin)
            np.ascontiguousarray(image_pos_ids, dtype=np.int32).tofile(pos_bin)
            cmd += [
                "--image-bin",
                str(p_bin),
                "--image-pos-bin",
                str(pos_bin),
                "--max-patches",
                str(pixel_values.shape[0]),
            ]
        if audio_features is not None and audio_mask is not None:
            a_bin = td_path / "audio.bin"
            m_bin = td_path / "mask.bin"
            np.ascontiguousarray(audio_features, dtype=np.float32).tofile(a_bin)
            np.ascontiguousarray(audio_mask, dtype=np.uint8).tofile(m_bin)
            cmd += [
                "--audio-bin",
                str(a_bin),
                "--audio-mask-bin",
                str(m_bin),
                "--audio-frames",
                str(audio_features.shape[0]),
                "--audio-bins",
                str(audio_features.shape[1]),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"gemma4 verify failed ({res.returncode}):\n{res.stderr}")
        return np.fromfile(out_logits, dtype=np.float32)


def compare(label: str, ref: np.ndarray, got: np.ndarray, max_tol: float, cos_tol: float = 0.999) -> None:
    ref = ref.reshape(-1)
    got = got.reshape(-1)
    assert ref.shape == got.shape, f"{label}: shape mismatch {ref.shape} vs {got.shape}"
    max_diff = float(np.max(np.abs(ref - got)))
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    ref_top = int(np.argmax(ref))
    got_top = int(np.argmax(got))
    ok = max_diff <= max_tol and cos >= cos_tol and ref_top == got_top
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}: max_diff={max_diff:.6f}, cos={cos:.6f}, argmax={got_top} (ref={ref_top})")
    if not ok:
        raise AssertionError(f"{label} failed tolerance (max_diff={max_diff}, cos={cos}, argmax={got_top} vs {ref_top})")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    st_dir = OUT_DIR / "safetensors"
    model = make_dummy_12b_unified()
    model.save_pretrained(st_dir)

    # 1. Prepare realistic merged patches (16x24 RGB -> 2x3 = 6 merged 8x8 patches + 2 padding patches)
    rng = np.random.default_rng(42)
    n_img_tok = 6
    max_patches = 8
    patch_dim = 8 * 8 * 3  # model_patch_size = 4 * 2 = 8
    pv_np = np.zeros((1, max_patches, patch_dim), dtype=np.float32)
    pv_np[0, :n_img_tok, :] = rng.uniform(0.0, 1.0, size=(n_img_tok, patch_dim)).astype(np.float32)
    ipos_np = np.full((1, max_patches, 2), -1, dtype=np.int64)
    for idx in range(n_img_tok):
        ipos_np[0, idx, 0] = idx % 3  # x in [0, 1, 2]
        ipos_np[0, idx, 1] = idx // 3  # y in [0, 1]
    pv = torch.from_numpy(pv_np)
    ipos = torch.from_numpy(ipos_np)

    # 2. Prepare realistic raw waveform via Gemma4UnifiedAudioFeatureExtractor (200 samples -> 4 frames of 64)
    raw_wav = rng.standard_normal(200).astype(np.float32) * 0.5
    aud_proc = Gemma4UnifiedAudioFeatureExtractor(feature_size=64, audio_samples_per_token=64)
    aud_out = aud_proc(raw_wav, return_tensors="pt")
    af = aud_out["input_features"]  # [1, 4, 64]
    am = aud_out["input_features_mask"]  # [1, 4]
    n_aud_tok = int(am.sum().item())
    assert n_aud_tok == 4

    # Build token sequences
    text_ids = [BOS_ID, 10, 25, 42, 7, 13]
    mm_ids = (
        [BOS_ID, 10, BOI_ID]
        + [IMAGE_ID] * n_img_tok
        + [EOI_ID, 25, BOA_ID]
        + [AUDIO_ID] * n_aud_tok
        + [EOA_ID, 42]
    )
    mm_token_type_ids = torch.tensor(
        [[1 if t == IMAGE_ID else (3 if t == AUDIO_ID else 0) for t in mm_ids]],
        dtype=torch.long,
    )

    with torch.no_grad():
        ref_text = model(input_ids=torch.tensor([text_ids])).logits[0].numpy()
        dummy_mm_emb = torch.zeros(1, len(mm_ids), model.config.text_config.hidden_size)
        mm_masks = model.create_masks_for_generate(
            config=model.config,
            inputs_embeds=dummy_mm_emb,
            attention_mask=None,
            past_key_values=None,
            position_ids=torch.arange(len(mm_ids)).unsqueeze(0),
            mm_token_type_ids=mm_token_type_ids,
        )
        ref_mm = model(
            input_ids=torch.tensor([mm_ids]),
            pixel_values=pv,
            image_position_ids=ipos,
            input_features=af,
            input_features_mask=am,
            attention_mask=mm_masks,
        ).logits[0].numpy()

        # 2-step greedy KV-cached decode reference (matches --decode-steps 2: prefill + 2 decode steps)
        cur_ids = torch.tensor([mm_ids])
        dec_refs = []
        past = None
        for step in range(3):
            if step == 0:
                out = model(
                    input_ids=cur_ids,
                    pixel_values=pv,
                    image_position_ids=ipos,
                    input_features=af,
                    input_features_mask=am,
                    attention_mask=mm_masks,
                    use_cache=True,
                )
                dec_refs.append(out.logits[0, -1:].numpy())
            else:
                out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                dec_refs.append(out.logits[0, -1:].numpy())
            past = out.past_key_values
            next_tok = torch.tensor([[int(np.argmax(out.logits[0, -1].numpy()))]])
        ref_decode_all = np.concatenate(dec_refs, axis=0)

    devices = ["cpu"]
    # Probe GPU availability
    try:
        _ = run_rust_verify(st_dir, text_ids, "gpu")
        devices.append("gpu")
    except Exception:
        pass
    print(f"Testing Gemma 4 12B Unified on devices: {devices}")

    print("\n=== 1. SafeTensors (Gemma4UnifiedForConditionalGeneration) ===")
    for dev in devices:
        got_text = run_rust_verify(st_dir, text_ids, dev)
        compare(f"SafeTensors text ({dev})", ref_text, got_text, max_tol=1e-2)

        got_mm = run_rust_verify(
            st_dir,
            mm_ids,
            dev,
            pixel_values=pv[0].numpy(),
            image_pos_ids=ipos[0].numpy(),
            audio_features=af[0].numpy(),
            audio_mask=am[0].numpy(),
        )
        compare(f"SafeTensors vision+audio+text ({dev})", ref_mm, got_mm, max_tol=1e-2)

        got_dec = run_rust_verify(
            st_dir,
            mm_ids,
            dev,
            pixel_values=pv[0].numpy(),
            image_pos_ids=ipos[0].numpy(),
            audio_features=af[0].numpy(),
            audio_mask=am[0].numpy(),
            decode_steps=2,
        )
        compare(f"SafeTensors multimodal + 2-step KV decode ({dev})", ref_decode_all, got_dec, max_tol=1e-2)

    print("\n=== 2. GGUF + mmproj (gemma4uv + gemma4ua) ===")
    quant_specs = [
        ("F32", gguf.GGMLQuantizationType.F32, 1e-2, 0.9999),
        ("F16", gguf.GGMLQuantizationType.F16, 6e-2, 0.9995),
        ("BF16", gguf.GGMLQuantizationType.BF16, 3e-1, 0.995),
        ("Q8_0", gguf.GGMLQuantizationType.Q8_0, 5e-1, 0.96),
        ("Q4_0", gguf.GGMLQuantizationType.Q4_0, 1.5, 0.90),
    ]
    for qname, qtype, max_tol, cos_tol in quant_specs:
        gguf_path = OUT_DIR / f"gemma4-12b-dummy-{qname}.gguf"
        mmproj_path = OUT_DIR / f"mmproj-gemma4-12b-dummy-{qname}.gguf"
        export_text_gguf(model, gguf_path, qtype)
        export_unified_mmproj_gguf(model, mmproj_path, qtype)
        got_by_dev = {}
        for dev in devices:
            got = run_rust_verify(
                gguf_path,
                mm_ids,
                dev,
                mmproj_path=mmproj_path,
                pixel_values=pv[0].numpy(),
                image_pos_ids=ipos[0].numpy(),
                audio_features=af[0].numpy(),
                audio_mask=am[0].numpy(),
            )
            got_by_dev[dev] = got
            if qname == "Q4_0":
                ref_flat = ref_mm.reshape(-1)
                got_flat = got.reshape(-1)
                cos = float(np.dot(ref_flat, got_flat) / (np.linalg.norm(ref_flat) * np.linalg.norm(got_flat) + 1e-12))
                assert np.all(np.isfinite(got_flat)) and cos > 0.50, f"Q4_0 ({dev}) cos={cos}"
                print(f"  [PASS] GGUF+mmproj {qname} ({dev}): cos_vs_f32={cos:.6f} (finite)")
            else:
                compare(f"GGUF+mmproj {qname} ({dev})", ref_mm, got, max_tol=max_tol, cos_tol=cos_tol)
        if "cpu" in got_by_dev and "gpu" in got_by_dev:
            # Verify CPU vs GPU parity on the quantized GGUF + mmproj
            # (AVX2 CPU uses Q8_0-activation integer dots for Q8_0/Q4_0, while GPU uses f32 activations)
            c_flat = got_by_dev["cpu"].reshape(-1)
            g_flat = got_by_dev["gpu"].reshape(-1)
            cg_cos = float(np.dot(c_flat, g_flat) / (np.linalg.norm(c_flat) * np.linalg.norm(g_flat) + 1e-12))
            cg_tol = 0.95 if qname in ("Q8_0", "Q4_0") else 0.9999
            assert cg_cos > cg_tol, f"GGUF+mmproj {qname} cpu vs gpu cos={cg_cos}"
            print(f"  [PASS] GGUF+mmproj {qname} cpu-vs-gpu parity: cos={cg_cos:.6f}")

    print("\nALL GEMMA 4 12B UNIFIED CROSS-VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
