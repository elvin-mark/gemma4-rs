#!/usr/bin/env python3
"""
Cross-validate Gemma 4 31B Dense (`Gemma4ForConditionalGeneration`: 5:1 sliding/full,
dense MLP, attention_k_eq_v=True, num_global_key_value_heads < num_key_value_heads,
use_bidirectional_attention="vision", standardized Vision Tower, no Audio Tower, no PLE,
no MoE) in both SafeTensors and GGUF + mmproj (F32/F16/BF16/Q8_0/Q4_0) formats on CPU
and GPU against official HuggingFace `transformers`.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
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
OUT_DIR = REPO_ROOT / "dummy_models" / "gemma4_31b_dense"

VOCAB_SIZE = 512
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
BOI_ID = 500
EOI_ID = 501
IMAGE_ID = 502
VIDEO_ID = 506


def make_dummy_31b_dense() -> Gemma4ForConditionalGeneration:
    """Create a tiny Gemma4ForConditionalGeneration mirroring 31B-it's exact architecture."""
    torch.manual_seed(3131)
    text_cfg = Gemma4TextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,  # 5 sliding + 1 full (5:1 pattern matching 31B's 60 layers)
        num_attention_heads=8,
        num_key_value_heads=4,  # 16 in 31B
        num_global_key_value_heads=1,  # 4 in 31B (4:1 SWA-to-full KV ratio)
        head_dim=32,
        global_head_dim=64,
        sliding_window=16,
        max_position_embeddings=256,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        use_bidirectional_attention="vision",
        final_logit_softcapping=30.0,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        tie_word_embeddings=True,
    )
    vision_cfg = Gemma4VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        patch_size=8,
        pooling_kernel_size=2,
        position_embedding_size=32,
        default_output_length=16,
        standardize=True,
        use_clipped_linears=False,
        rms_norm_eps=1e-6,
    )
    cfg = Gemma4Config(
        text_config=text_cfg,
        vision_config=vision_cfg,
        audio_config=None,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        tie_word_embeddings=True,
    )
    model = Gemma4ForConditionalGeneration(cfg).eval().float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "position_embedding_table" in name:
                p.copy_(0.2 * torch.randn_like(p))
            elif "std_bias" in name:
                p.copy_(0.05 * torch.randn_like(p))
            elif "std_scale" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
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
    model: Gemma4ForConditionalGeneration,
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

    tokens = [f"tok_{i}" for i in range(VOCAB_SIZE)]
    tokens[PAD_ID] = "<pad>"
    tokens[EOS_ID] = "<eos>"
    tokens[BOS_ID] = "<bos>"
    tokens[BOI_ID] = "<|image>"
    tokens[EOI_ID] = "<image|>"
    tokens[IMAGE_ID] = "<|image|>"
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


def export_vision_mmproj_gguf(
    model: Gemma4ForConditionalGeneration,
    out_path: Path,
    qtype: gguf.GGMLQuantizationType,
) -> None:
    """Export Gemma 4 31B standardized Vision Tower mmproj (gemma4v, no audio)."""
    vc = model.config.vision_config
    w = gguf.GGUFWriter(str(out_path), arch="clip")
    w.add_name(out_path.stem)
    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.has_audio_encoder", False)
    w.add_string("clip.vision.projector_type", "gemma4v")
    w.add_uint32("clip.vision.embedding_length", vc.hidden_size)
    w.add_uint32("clip.vision.feed_forward_length", vc.intermediate_size)
    w.add_uint32("clip.vision.block_count", vc.num_hidden_layers)
    w.add_uint32("clip.vision.attention.head_count", vc.num_attention_heads)
    w.add_uint32("clip.vision.patch_size", vc.patch_size)
    w.add_uint32("clip.vision.projector.scale_factor", vc.pooling_kernel_size)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", float(vc.rms_norm_eps))

    sd = model.state_dict()

    def add_f32(name: str, arr: np.ndarray) -> None:
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    def add_mat(name: str, arr: np.ndarray) -> None:
        data, dt = maybe_quantize_2d(arr, qtype)
        w.add_tensor(name, data, raw_dtype=dt)

    # Patch embedder input_proj -> 4D CHW [n_embd, 3, p, p] (matching llama.cpp Gemma4VisionAudioModel)
    pe_w = sd["model.vision_tower.patch_embedder.input_proj.weight"].detach().cpu().float()
    n_embd, ksize_sq_c = pe_w.shape
    p = int((ksize_sq_c // 3) ** 0.5)
    pe_4d = pe_w.reshape(n_embd, p, p, 3).permute(0, 3, 1, 2).contiguous().numpy()
    add_f32("v.patch_embd.weight", pe_4d)
    add_f32(
        "v.position_embd.weight",
        sd["model.vision_tower.patch_embedder.position_embedding_table"].detach().cpu().float().numpy(),
    )

    for i in range(vc.num_hidden_layers):
        lp = f"model.vision_tower.encoder.layers.{i}"
        add_f32(f"v.blk.{i}.ln1.weight", sd[f"{lp}.input_layernorm.weight"].numpy())
        add_f32(f"v.blk.{i}.attn_post_norm.weight", sd[f"{lp}.post_attention_layernorm.weight"].numpy())
        add_f32(f"v.blk.{i}.ln2.weight", sd[f"{lp}.pre_feedforward_layernorm.weight"].numpy())
        add_f32(f"v.blk.{i}.ffn_post_norm.weight", sd[f"{lp}.post_feedforward_layernorm.weight"].numpy())
        add_mat(f"v.blk.{i}.attn_q.weight", sd[f"{lp}.self_attn.q_proj.linear.weight"].numpy())
        add_mat(f"v.blk.{i}.attn_k.weight", sd[f"{lp}.self_attn.k_proj.linear.weight"].numpy())
        add_mat(f"v.blk.{i}.attn_v.weight", sd[f"{lp}.self_attn.v_proj.linear.weight"].numpy())
        add_mat(f"v.blk.{i}.attn_out.weight", sd[f"{lp}.self_attn.o_proj.linear.weight"].numpy())
        add_f32(f"v.blk.{i}.attn_q_norm.weight", sd[f"{lp}.self_attn.q_norm.weight"].numpy())
        add_f32(f"v.blk.{i}.attn_k_norm.weight", sd[f"{lp}.self_attn.k_norm.weight"].numpy())
        add_mat(f"v.blk.{i}.ffn_gate.weight", sd[f"{lp}.mlp.gate_proj.linear.weight"].numpy())
        add_mat(f"v.blk.{i}.ffn_up.weight", sd[f"{lp}.mlp.up_proj.linear.weight"].numpy())
        add_mat(f"v.blk.{i}.ffn_down.weight", sd[f"{lp}.mlp.down_proj.linear.weight"].numpy())

    if "model.vision_tower.std_bias" in sd:
        add_f32("v.std_bias", sd["model.vision_tower.std_bias"].numpy())
        add_f32("v.std_scale", sd["model.vision_tower.std_scale"].numpy())

    add_mat("mm.input_projection.weight", sd["model.embed_vision.embedding_projection.weight"].numpy())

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
        raise AssertionError(
            f"{label} failed tolerance (max_diff={max_diff}, cos={cos}, argmax={got_top} vs {ref_top})"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    st_dir = OUT_DIR / "safetensors"
    model = make_dummy_31b_dense()
    model.save_pretrained(st_dir)

    # 4x4 grid of 8x8 patches with 2x2 pooling -> 4 soft tokens, padded to 20 patches
    rng = np.random.default_rng(31)
    grid_h, grid_w = 4, 4
    n_real = grid_h * grid_w
    max_patches = 20
    patch_dim = 8 * 8 * 3
    n_img_tok = n_real // (2 * 2)  # 4 soft tokens
    pv_np = np.zeros((1, max_patches, patch_dim), dtype=np.float32)
    pv_np[0, :n_real, :] = rng.uniform(0.0, 1.0, size=(n_real, patch_dim)).astype(np.float32)
    ipos_np = np.full((1, max_patches, 2), -1, dtype=np.int64)
    for py in range(grid_h):
        for px in range(grid_w):
            idx = py * grid_w + px
            ipos_np[0, idx, 0] = px
            ipos_np[0, idx, 1] = py
    pv = torch.from_numpy(pv_np)
    ipos = torch.from_numpy(ipos_np)

    text_ids = [BOS_ID, 10, 25, 42, 7, 13]
    vis_ids = [BOS_ID, 10, BOI_ID] + [IMAGE_ID] * n_img_tok + [EOI_ID, 25, 42]
    mm_tt = torch.tensor([[1 if t == IMAGE_ID else 0 for t in vis_ids]], dtype=torch.long)

    with torch.no_grad():
        ref_text = model(input_ids=torch.tensor([text_ids])).logits[0].numpy()
        dummy_emb = torch.zeros(1, len(vis_ids), model.config.text_config.hidden_size)
        vis_masks = model.create_masks_for_generate(
            config=model.config,
            inputs_embeds=dummy_emb,
            attention_mask=None,
            past_key_values=None,
            position_ids=torch.arange(len(vis_ids)).unsqueeze(0),
            mm_token_type_ids=mm_tt,
        )
        ref_vis = model(
            input_ids=torch.tensor([vis_ids]),
            pixel_values=pv,
            image_position_ids=ipos,
            attention_mask=vis_masks,
        ).logits[0].numpy()

        dec_refs = []
        past = None
        for step in range(3):
            if step == 0:
                out = model(
                    input_ids=torch.tensor([vis_ids]),
                    pixel_values=pv,
                    image_position_ids=ipos,
                    attention_mask=vis_masks,
                    use_cache=True,
                )
            else:
                out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            dec_refs.append(out.logits[0, -1:].numpy())
            past = out.past_key_values
            next_tok = torch.tensor([[int(np.argmax(out.logits[0, -1].numpy()))]])
        ref_decode_all = np.concatenate(dec_refs, axis=0)

    devices = ["cpu"]
    try:
        _ = run_rust_verify(st_dir, text_ids, "gpu")
        devices.append("gpu")
    except Exception:
        pass
    print(f"Testing Gemma 4 31B Dense on devices: {devices}")

    print("\n=== 1. SafeTensors (Gemma4ForConditionalGeneration — 31B Dense) ===")
    for dev in devices:
        got_text = run_rust_verify(st_dir, text_ids, dev)
        compare(f"SafeTensors text ({dev})", ref_text, got_text, max_tol=1e-2)

        got_vis = run_rust_verify(
            st_dir, vis_ids, dev, pixel_values=pv[0].numpy(), image_pos_ids=ipos[0].numpy()
        )
        compare(f"SafeTensors vision+text ({dev})", ref_vis, got_vis, max_tol=1e-2)

        got_dec = run_rust_verify(
            st_dir,
            vis_ids,
            dev,
            pixel_values=pv[0].numpy(),
            image_pos_ids=ipos[0].numpy(),
            decode_steps=2,
        )
        compare(f"SafeTensors vision + 2-step KV decode ({dev})", ref_decode_all, got_dec, max_tol=1e-2)

    print("\n=== 2. GGUF + mmproj (gemma4v standardized Vision Tower) ===")
    quant_specs = [
        ("F32", gguf.GGMLQuantizationType.F32, 1e-2, 0.9999),
        ("F16", gguf.GGMLQuantizationType.F16, 6e-2, 0.9995),
        ("BF16", gguf.GGMLQuantizationType.BF16, 3e-1, 0.995),
        ("Q8_0", gguf.GGMLQuantizationType.Q8_0, 5e-1, 0.96),
        ("Q4_0", gguf.GGMLQuantizationType.Q4_0, 1.5, 0.90),
    ]
    for qname, qtype, max_tol, cos_tol in quant_specs:
        gguf_path = OUT_DIR / f"gemma4-31b-dummy-{qname}.gguf"
        mmproj_path = OUT_DIR / f"mmproj-gemma4-31b-dummy-{qname}.gguf"
        export_text_gguf(model, gguf_path, qtype)
        export_vision_mmproj_gguf(model, mmproj_path, qtype)
        got_by_dev = {}
        for dev in devices:
            got = run_rust_verify(
                gguf_path,
                vis_ids,
                dev,
                mmproj_path=mmproj_path,
                pixel_values=pv[0].numpy(),
                image_pos_ids=ipos[0].numpy(),
            )
            got_by_dev[dev] = got
            if qname == "Q4_0":
                ref_flat = ref_vis.reshape(-1)
                got_flat = got.reshape(-1)
                cos = float(
                    np.dot(ref_flat, got_flat)
                    / (np.linalg.norm(ref_flat) * np.linalg.norm(got_flat) + 1e-12)
                )
                assert np.all(np.isfinite(got_flat)) and cos > 0.50, f"Q4_0 ({dev}) cos={cos}"
                print(f"  [PASS] GGUF+mmproj {qname} ({dev}): cos_vs_f32={cos:.6f} (finite)")
            else:
                compare(f"GGUF+mmproj {qname} ({dev})", ref_vis, got, max_tol=max_tol, cos_tol=cos_tol)
        if "cpu" in got_by_dev and "gpu" in got_by_dev:
            c_flat = got_by_dev["cpu"].reshape(-1)
            g_flat = got_by_dev["gpu"].reshape(-1)
            cg_cos = float(
                np.dot(c_flat, g_flat) / (np.linalg.norm(c_flat) * np.linalg.norm(g_flat) + 1e-12)
            )
            cg_tol = 0.95 if qname in ("Q8_0", "Q4_0") else 0.9999
            assert cg_cos > cg_tol, f"GGUF+mmproj {qname} cpu vs gpu cos={cg_cos}"
            print(f"  [PASS] GGUF+mmproj {qname} cpu-vs-gpu parity: cos={cg_cos:.6f}")

    print("\nALL GEMMA 4 31B DENSE CROSS-VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
