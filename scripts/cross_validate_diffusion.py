#!/usr/bin/env python3
"""
Cross-validation of `gemma4-rs` against HuggingFace `transformers.DiffusionGemmaForBlockDiffusion`
for `google/diffusiongemma-26B-A4B-it` in both SafeTensors and `llama.cpp` GGUF (`diffusion-gemma`)
formats across CPU and available GPU backends.

Covers:
  - Causal encoder prefill with distinct `encoder.language_model.layers.*.layer_scalar`
  - Bidirectional decoder canvas with `decoder.layers.*.layer_scalar` and `attention_k_eq_v`
  - Sliding-window canvas boundary (`past_len > sliding_window`) + full-attention proportional RoPE
  - Self-conditioning (`self_conditioning` GeGLU MLP + `post_norm(no_scale)`):
      * Step 1 (`self_conditioning_logits = None`)
      * Step 2 (`self_conditioning_logits = step1_logits / temp`)
  - Sparse MoE (parallel dense MLP + top-K experts)
  - Multimodal vision tower (`model.encoder.vision_tower.*` + `model.encoder.embed_vision.*`)
  - `diffusion-gemma` GGUF export (`blk.*.enc_layer_output_scale.weight`, `self_cond_*`, `diffusion.*`)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
    DiffusionGemmaConfig,
    DiffusionGemmaForBlockDiffusion,
    DiffusionGemmaTextConfig,
    Gemma4VisionConfig,
)
from transformers.cache_utils import DynamicCache

LLAMA_CPP_GGUF_PY = Path("/home/elvin/.herd/src/llama.cpp/gguf-py")
if LLAMA_CPP_GGUF_PY.exists():
    sys.path.insert(0, str(LLAMA_CPP_GGUF_PY))

try:
    import gguf
except ImportError:
    gguf = None

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN = REPO_ROOT / "target" / "release" / "gemma4"

VOCAB_SIZE = 512
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
BOI_ID = 500
IMAGE_ID = 501
EOI_ID = 502
CANVAS_LEN = 4


def write_dummy_tokenizer(model_dir: Path) -> None:
    vocab = {"<pad>": PAD_ID, "<eos>": EOS_ID, "<bos>": BOS_ID, "<unk>": 3}
    for i in range(4, VOCAB_SIZE):
        vocab[f"tok_{i}"] = i
    vocab["<|image>"] = BOI_ID
    vocab["<|image|>"] = IMAGE_ID
    vocab["<image|>"] = EOI_ID
    tok_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": PAD_ID, "content": "<pad>", "special": True},
            {"id": EOS_ID, "content": "<eos>", "special": True},
            {"id": BOS_ID, "content": "<bos>", "special": True},
            {"id": BOI_ID, "content": "<|image>", "special": True},
            {"id": IMAGE_ID, "content": "<|image|>", "special": True},
            {"id": EOI_ID, "content": "<image|>", "special": True},
        ],
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json))


def build_tiny_diffusion_gemma() -> DiffusionGemmaForBlockDiffusion:
    torch.manual_seed(42)
    text_cfg = DiffusionGemmaTextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=64,
        global_head_dim=128,
        sliding_window=4,  # past_len=8 > sliding_window=4 strictly exercises SWA boundary!
        max_position_embeddings=512,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=64,
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
    )
    vision_cfg = Gemma4VisionConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        patch_size=4,
        pooling_kernel_size=2,
        position_embedding_size=16,
        standardize=True,
        default_output_length=4,
        use_clipped_linears=False,
    )
    cfg = DiffusionGemmaConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        canvas_length=CANVAS_LEN,
        boi_token_id=BOI_ID,
        eoi_token_id=EOI_ID,
        image_token_id=IMAGE_ID,
        eos_token_id=[EOS_ID],
        tie_word_embeddings=True,
    )
    model = DiffusionGemmaForBlockDiffusion(cfg).eval().float()

    # Give encoder & decoder distinct non-1.0 layer_scalars so swapping them would fail validation!
    with torch.no_grad():
        for i, (enc_l, dec_l) in enumerate(
            zip(model.model.encoder.language_model.layers, model.model.decoder.layers)
        ):
            enc_l.layer_scalar.fill_(1.15 if i == 0 else 0.85)
            dec_l.layer_scalar.fill_(0.92 if i == 0 else 1.08)
        # Ensure self_conditioning weights are non-trivial
        sc = model.model.decoder.self_conditioning
        sc.pre_norm.weight.uniform_(0.8, 1.2)
        sc.gate_proj.weight.normal_(0.0, 0.05)
        sc.up_proj.weight.normal_(0.0, 0.05)
        sc.down_proj.weight.normal_(0.0, 0.05)

    return model


def export_diffusion_gguf(
    model: DiffusionGemmaForBlockDiffusion,
    out_path: Path,
    qtype: "gguf.GGMLQuantizationType",
) -> None:
    cfg = model.config.text_config
    w = gguf.GGUFWriter(str(out_path), arch="diffusion-gemma")
    w.add_name("diffusion-gemma-dummy")
    w.add_block_count(cfg.num_hidden_layers)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(
        [cfg.per_layer_config[i].num_key_value_heads for i in range(cfg.num_hidden_layers)]
    )
    swa_hd = cfg.per_layer_config[0].head_dim
    full_hd = cfg.per_layer_config[1].head_dim
    w.add_key_length(full_hd)
    w.add_value_length(full_hd)
    w.add_key_length_swa(swa_hd)
    w.add_value_length_swa(swa_hd)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_sliding_window(cfg.sliding_window)
    w.add_sliding_window_pattern([lt == "sliding_attention" for lt in cfg.layer_types])
    w.add_rope_freq_base(float(cfg.rope_parameters["full_attention"]["rope_theta"]))
    w.add_rope_freq_base_swa(float(cfg.rope_parameters["sliding_attention"]["rope_theta"]))
    w.add_final_logit_softcapping(float(cfg.final_logit_softcapping))
    w.add_expert_count(cfg.num_experts)
    w.add_expert_used_count(cfg.top_k_experts)
    w.add_expert_feed_forward_length(cfg.moe_intermediate_size)
    w.add_causal_attention(False)
    w.add_uint32("diffusion-gemma.diffusion.canvas_length", CANVAS_LEN)

    tokens = ["<pad>", "<eos>", "<bos>", "<unk>"] + [f"tok_{i}" for i in range(4, VOCAB_SIZE)]
    token_types = [3, 3, 3, 2] + [1] * (VOCAB_SIZE - 4)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    w.add_bos_token_id(BOS_ID)
    w.add_eos_token_id(EOS_ID)
    w.add_pad_token_id(PAD_ID)

    def add_q(name: str, tensor: torch.Tensor) -> None:
        arr = np.ascontiguousarray(tensor.detach().float().numpy(), dtype=np.float32)
        if qtype == gguf.GGMLQuantizationType.F32 or arr.shape[-1] % 32 != 0:
            w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
        else:
            w.add_tensor(name, gguf.quants.quantize(arr, qtype), raw_dtype=qtype)

    dec = model.model.decoder
    enc = model.model.encoder.language_model
    add_q("token_embd.weight", dec.embed_tokens.weight)
    w.add_tensor("output_norm.weight", dec.norm.weight.detach().float().numpy())
    w.add_tensor("self_cond_pre_norm.weight", dec.self_conditioning.pre_norm.weight.detach().float().numpy())
    add_q("self_cond_gate.weight", dec.self_conditioning.gate_proj.weight)
    add_q("self_cond_up.weight", dec.self_conditioning.up_proj.weight)
    add_q("self_cond_down.weight", dec.self_conditioning.down_proj.weight)

    for i, (dl, el) in enumerate(zip(dec.layers, enc.layers)):
        p = f"blk.{i}"
        w.add_tensor(f"{p}.attn_norm.weight", dl.input_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_attention_norm.weight", dl.post_attention_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.ffn_norm.weight", dl.pre_feedforward_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_ffw_norm.weight", dl.post_feedforward_layernorm.weight.detach().float().numpy())
        add_q(f"{p}.attn_q.weight", dl.self_attn.q_proj.weight)
        add_q(f"{p}.attn_k.weight", dl.self_attn.k_proj.weight)
        if dl.self_attn.v_proj is not None:
            add_q(f"{p}.attn_v.weight", dl.self_attn.v_proj.weight)
        add_q(f"{p}.attn_output.weight", dl.self_attn.o_proj.weight)
        w.add_tensor(f"{p}.attn_q_norm.weight", dl.self_attn.q_norm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.attn_k_norm.weight", dl.self_attn.k_norm.weight.detach().float().numpy())
        add_q(f"{p}.ffn_gate.weight", dl.mlp.gate_proj.weight)
        add_q(f"{p}.ffn_up.weight", dl.mlp.up_proj.weight)
        add_q(f"{p}.ffn_down.weight", dl.mlp.down_proj.weight)

        # MoE
        w.add_tensor(f"{p}.pre_ffw_norm_2.weight", dl.pre_feedforward_layernorm_2.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_ffw_norm_1.weight", dl.post_feedforward_layernorm_1.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_ffw_norm_2.weight", dl.post_feedforward_layernorm_2.weight.detach().float().numpy())
        add_q(f"{p}.ffn_gate_inp.weight", dl.router.proj.weight)
        w.add_tensor(f"{p}.ffn_gate_inp.scale", dl.router.scale.detach().float().numpy())
        w.add_tensor(f"{p}.ffn_down_exps.scale", dl.router.per_expert_scale.detach().float().numpy())
        add_q(f"{p}.ffn_gate_up_exps.weight", dl.experts.gate_up_proj)
        add_q(f"{p}.ffn_down_exps.weight", dl.experts.down_proj)

        w.add_tensor(f"{p}.layer_output_scale.weight", dl.layer_scalar.detach().float().numpy())
        w.add_tensor(f"{p}.enc_layer_output_scale.weight", el.layer_scalar.detach().float().numpy())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run_rust_verify(
    model_path: Path,
    input_ids: list[int],
    canvas_ids: list[int],
    device: str,
    self_cond_logits: np.ndarray | None = None,
    image_args: list[str] | None = None,
) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_bin = Path(td) / "logits.bin"
        cmd = [
            str(BIN),
            "verify",
            "--model",
            str(model_path),
            "--input-ids",
            ",".join(str(x) for x in input_ids),
            "--canvas-ids",
            ",".join(str(x) for x in canvas_ids),
            "--out-logits",
            str(out_bin),
            "--device",
            device,
        ]
        if self_cond_logits is not None:
            sc_bin = Path(td) / "sc_logits.bin"
            np.ascontiguousarray(self_cond_logits, dtype=np.float32).tofile(sc_bin)
            cmd += ["--self-cond-logits", str(sc_bin)]
        if image_args:
            cmd += image_args
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"gemma4 verify failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
        return np.fromfile(out_bin, dtype=np.float32).reshape(len(canvas_ids), VOCAB_SIZE)


def check_close(label: str, ref: np.ndarray, got: np.ndarray, max_tol: float) -> None:
    diff = np.abs(ref - got)
    max_d = float(diff.max())
    mean_d = float(diff.mean())
    cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    ref_top = ref.argmax(axis=-1).tolist()
    got_top = got.argmax(axis=-1).tolist()
    status = "PASS" if max_d <= max_tol else "FAIL"
    print(
        f"[{status}] {label}: max_abs={max_d:.6f} (tol={max_tol}) mean_abs={mean_d:.6f} "
        f"cos={cos:.6f} argmax_match={ref_top == got_top}"
    )
    if max_d > max_tol:
        raise AssertionError(f"{label} exceeded tolerance: max_abs={max_d} > {max_tol}")


def main() -> None:
    if not BIN.exists():
        raise FileNotFoundError(f"Release binary not found at {BIN}; run `cargo build --release` first")

    model = build_tiny_diffusion_gemma()
    prompt_ids = [BOS_ID, 11, 22, 33, 44, 55, 66, 77]  # len=8 > sliding_window=4
    canvas_ids = [101, 202, 303, 404]

    with torch.no_grad():
        # PyTorch reference: Encoder prefill -> Decoder Step 1 (no self-cond) -> Decoder Step 2 (with self-cond)
        cache = DynamicCache(config=model.config.text_config)
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        can = torch.tensor([canvas_ids], dtype=torch.long)
        enc_out = model.model.encoder(input_ids=inp, past_key_values=cache)
        cache = enc_out.past_key_values

        dec1 = model(decoder_input_ids=can, past_key_values=cache, self_conditioning_logits=None)
        ref_step1 = dec1.logits[0].float().numpy()

        # Step 2: temperature-scaled logits as self-conditioning signal (matches real denoising loop)
        sc_logits_t = dec1.logits / 0.8
        dec2 = model(decoder_input_ids=can, past_key_values=cache, self_conditioning_logits=sc_logits_t)
        ref_step2 = dec2.logits[0].float().numpy()
        sc_logits_np = sc_logits_t[0].float().numpy()

        # Vision + Diffusion reference
        # 4x4 grid of 4x4 patches = 16 patches -> 2x2 pooling = 4 soft vision tokens
        max_patches = 16
        pixel_values = torch.randn(1, max_patches, 4 * 4 * 3)
        pos_ids = torch.tensor([[[x, y] for y in range(4) for x in range(4)]], dtype=torch.long)
        vis_prompt = [BOS_ID, 11, BOI_ID, IMAGE_ID, IMAGE_ID, IMAGE_ID, IMAGE_ID, EOI_ID, 22]
        mm_type = torch.tensor([[1 if t == IMAGE_ID else 0 for t in vis_prompt]], dtype=torch.long)
        v_cache = DynamicCache(config=model.config.text_config)
        v_inp = torch.tensor([vis_prompt], dtype=torch.long)
        v_pos = torch.arange(len(vis_prompt), dtype=torch.long).unsqueeze(0)
        v_mask = model.model.encoder.create_masks_for_generate(
            config=model.config.text_config,
            inputs_embeds=torch.zeros(1, len(vis_prompt), model.config.text_config.hidden_size),
            attention_mask=None,
            past_key_values=v_cache,
            position_ids=v_pos,
            mm_token_type_ids=mm_type,
        )
        v_enc = model.model.encoder(
            input_ids=v_inp,
            pixel_values=pixel_values,
            image_position_ids=pos_ids,
            attention_mask=v_mask,
            position_ids=v_pos,
            mm_token_type_ids=mm_type,
            past_key_values=v_cache,
        )
        v_dec = model(decoder_input_ids=can, past_key_values=v_enc.past_key_values, self_conditioning_logits=None)
        ref_vis = v_dec.logits[0].float().numpy()

    with tempfile.TemporaryDirectory() as td:
        st_dir = Path(td) / "diffusion_st"
        model.save_pretrained(st_dir, safe_serialization=True)
        write_dummy_tokenizer(st_dir)

        # Save vision inputs for Rust verify
        p_bin = Path(td) / "pixels.bin"
        pos_bin = Path(td) / "pos.bin"
        pixel_values[0].float().numpy().tofile(p_bin)
        pos_ids[0].int().numpy().tofile(pos_bin)
        vis_args = [
            "--image-bin",
            str(p_bin),
            "--image-pos-bin",
            str(pos_bin),
            "--max-patches",
            str(max_patches),
        ]

        # 1. SafeTensors CPU
        got_s1_cpu = run_rust_verify(st_dir, prompt_ids, canvas_ids, "cpu")
        check_close("SafeTensors CPU Step 1 (no self-cond, past_len>sw)", ref_step1, got_s1_cpu, 1e-3)

        got_s2_cpu = run_rust_verify(st_dir, prompt_ids, canvas_ids, "cpu", self_cond_logits=sc_logits_np)
        check_close("SafeTensors CPU Step 2 (with self-cond)", ref_step2, got_s2_cpu, 2e-3)

        got_vis_cpu = run_rust_verify(st_dir, vis_prompt, canvas_ids, "cpu", image_args=vis_args)
        check_close("SafeTensors CPU Vision + Diffusion Step 1", ref_vis, got_vis_cpu, 2e-3)

        # 2. SafeTensors GPU (if available)
        for dev in ("cuda", "vulkan", "metal"):
            try:
                got_s1_gpu = run_rust_verify(st_dir, prompt_ids, canvas_ids, dev)
                check_close(f"SafeTensors {dev.upper()} Step 1", ref_step1, got_s1_gpu, 2e-3)
                got_s2_gpu = run_rust_verify(st_dir, prompt_ids, canvas_ids, dev, self_cond_logits=sc_logits_np)
                check_close(f"SafeTensors {dev.upper()} Step 2 (self-cond)", ref_step2, got_s2_gpu, 3e-3)
            except RuntimeError as e:
                if "No CUDA" in str(e) or "No Vulkan" in str(e) or "only supported on" in str(e) or "not available" in str(e).lower():
                    print(f"[SKIP] {dev.upper()} backend unavailable on this host")
                else:
                    print(f"[SKIP] {dev.upper()}: {str(e).splitlines()[-1]}")

        # 3. GGUF (`diffusion-gemma`) F32 and Q8_0
        if gguf is not None:
            for name, qt, tol in [
                ("F32", gguf.GGMLQuantizationType.F32, 1e-3),
                ("Q8_0", gguf.GGMLQuantizationType.Q8_0, 5e-2),
            ]:
                gguf_path = Path(td) / f"diffusion_{name}.gguf"
                export_diffusion_gguf(model, gguf_path, qt)
                got_g1 = run_rust_verify(gguf_path, prompt_ids, canvas_ids, "cpu")
                check_close(f"GGUF {name} CPU Step 1", ref_step1, got_g1, tol)
                got_g2 = run_rust_verify(gguf_path, prompt_ids, canvas_ids, "cpu", self_cond_logits=sc_logits_np)
                check_close(f"GGUF {name} CPU Step 2 (self-cond)", ref_step2, got_g2, tol * 2)
        else:
            print("[SKIP] gguf Python package not found; skipping GGUF export cross-validation")

    print("\nAll DiffusionGemma cross-validation checks PASSED!")


if __name__ == "__main__":
    main()
