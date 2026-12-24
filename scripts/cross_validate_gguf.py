#!/usr/bin/env python3
"""
Cross-validate gemma4-rs GGUF support (F32, F16, BF16, Q8_0, Q4_0, Q4_K_M)
against the real compiled llama.cpp (`libllama.so` + `llama-quantize`)
for dummy Gemma 4 E2B, E4B, and 26B-A4B models on both CPU and Vulkan GPU.
"""

import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

LLAMA_CPP_DIR = Path("/home/elvin/.herd/src/llama.cpp")
LLAMA_BIN_DIR = LLAMA_CPP_DIR / "build" / "bin"
LLAMA_QUANTIZE = LLAMA_BIN_DIR / "llama-quantize"
LIBLLAMA_SO = LLAMA_BIN_DIR / "libllama.so"

sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
import gguf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "gemma4"
GGUF_OUT_DIR = REPO_ROOT / "dummy_models" / "gguf"

VOCAB_SIZE = 512
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2


# ============================================================================
# ctypes bindings to real llama.cpp (libllama.so)
# ============================================================================

class LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


def get_llama_cpp_logits(gguf_path: Path, token_ids: list[int]) -> np.ndarray:
    """Run real llama.cpp via a small compiled C++ helper linked against libllama.so."""
    helper = GGUF_OUT_DIR / "llama_logits_helper"
    if not helper.exists():
        build_llama_helper(helper)

    with tempfile.TemporaryDirectory() as td:
        out_bin = Path(td) / "llama_logits.bin"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
        proc = subprocess.run(
            [str(helper), str(gguf_path), ",".join(str(x) for x in token_ids), str(out_bin)],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            print("LLAMA.CPP STDERR:\n", proc.stderr)
            raise RuntimeError(f"llama.cpp helper failed on {gguf_path.name}")
        return np.fromfile(out_bin, dtype=np.float32)


def build_llama_helper(helper_path: Path) -> None:
    """Compile a tiny C++ helper that calls llama.cpp's public C API to dump exact logits."""
    src_path = helper_path.with_suffix(".cpp")
    src_path.write_text(
        r'''
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void null_log(enum ggml_log_level, const char *, void *) {}

int main(int argc, char **argv) {
    if (argc < 4) return 1;
    llama_log_set(null_log, nullptr);
    llama_backend_init();

    const char *model_path = argv[1];
    std::string ids_str = argv[2];
    const char *out_path = argv[3];

    std::vector<llama_token> tokens;
    std::stringstream ss(ids_str);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) tokens.push_back(std::stoi(item));
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // deterministic CPU reference
    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path);
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 128;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        return 3;
    }

    llama_batch batch = llama_batch_init((int)tokens.size(), 0, 1);
    batch.n_tokens = (int)tokens.size();
    for (int i = 0; i < (int)tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == (int)tokens.size() - 1) ? 1 : 0;
    }

    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "llama_decode failed\n");
        return 4;
    }

    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float *logits = llama_get_logits_ith(ctx, (int)tokens.size() - 1);
    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(logits), n_vocab * sizeof(float));
    ofs.close();

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
'''
    )
    cmd = [
        "g++", "-O2", "-std=c++17",
        str(src_path),
        f"-I{LLAMA_CPP_DIR / 'include'}",
        f"-I{LLAMA_CPP_DIR / 'ggml' / 'include'}",
        f"-L{LLAMA_BIN_DIR}",
        "-lllama", "-lggml",
        f"-Wl,-rpath,{LLAMA_BIN_DIR}",
        "-o", str(helper_path),
    ]
    subprocess.run(cmd, check=True)


# ============================================================================
# Export dummy HF Gemma4ForConditionalGeneration -> llama.cpp Gemma 4 GGUF (F32)
# ============================================================================

def export_gemma4_to_gguf(model: Gemma4ForConditionalGeneration, out_path: Path) -> None:
    cfg = model.config.text_config
    w = gguf.GGUFWriter(str(out_path), arch="gemma4")

    w.add_name(out_path.stem)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)

    # Feed-forward length per layer (handles double-wide MLP on E2B!)
    first_shared = cfg.num_hidden_layers - cfg.num_kv_shared_layers
    ff_lengths = [
        cfg.intermediate_size * (2 if (cfg.use_double_wide_mlp and cfg.num_kv_shared_layers > 0 and i >= first_shared) else 1)
        for i in range(cfg.num_hidden_layers)
    ]
    w.add_array("gemma4.feed_forward_length", ff_lengths)

    w.add_head_count(cfg.num_attention_heads)
    kv_heads = [
        (cfg.per_layer_config[i].num_key_value_heads)
        for i in range(cfg.num_hidden_layers)
    ]
    w.add_array("gemma4.attention.head_count_kv", kv_heads)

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

    # Embedded dummy tokenizer metadata
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>"] + [f"tok_{i}" for i in range(4, VOCAB_SIZE)]
    token_types = [3, 3, 3, 2] + [1] * (VOCAB_SIZE - 4)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    w.add_bos_token_id(BOS_ID)
    w.add_eos_token_id(EOS_ID)
    w.add_pad_token_id(PAD_ID)

    # Export tensors in llama.cpp Gemma 4 naming
    lm = model.model.language_model
    w.add_tensor("token_embd.weight", lm.embed_tokens.weight.detach().float().numpy())
    w.add_tensor("output_norm.weight", lm.norm.weight.detach().float().numpy())

    # Proportional RoPE frequency divisors for full_attention layers
    full_hd = cfg.per_layer_config["full_attention"].head_dim
    partial = float(cfg.rope_parameters["full_attention"].get("partial_rotary_factor", 0.25))
    rope_angles = int(partial * full_hd // 2)
    rope_freqs = np.ones((full_hd // 2,), dtype=np.float32)
    rope_freqs[rope_angles:] = 1e30  # NoPE dimensions
    w.add_tensor("rope_freqs.weight", rope_freqs)

    if cfg.hidden_size_per_layer_input > 0:
        w.add_tensor("per_layer_token_embd.weight", lm.embed_tokens_per_layer.weight.detach().float().numpy())
        w.add_tensor("per_layer_model_proj.weight", lm.per_layer_model_projection.weight.detach().float().numpy())
        w.add_tensor("per_layer_proj_norm.weight", lm.per_layer_projection_norm.weight.detach().float().numpy())

    for i, layer in enumerate(lm.layers):
        p = f"blk.{i}"
        w.add_tensor(f"{p}.attn_norm.weight", layer.input_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.attn_q.weight", layer.self_attn.q_proj.weight.detach().float().numpy())
        w.add_tensor(f"{p}.attn_q_norm.weight", layer.self_attn.q_norm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.attn_output.weight", layer.self_attn.o_proj.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_attention_norm.weight", layer.post_attention_layernorm.weight.detach().float().numpy())

        if not layer.self_attn.is_kv_shared_layer:
            w.add_tensor(f"{p}.attn_k.weight", layer.self_attn.k_proj.weight.detach().float().numpy())
            w.add_tensor(f"{p}.attn_k_norm.weight", layer.self_attn.k_norm.weight.detach().float().numpy())
            if layer.self_attn.v_proj is not None:
                w.add_tensor(f"{p}.attn_v.weight", layer.self_attn.v_proj.weight.detach().float().numpy())

        w.add_tensor(f"{p}.ffn_norm.weight", layer.pre_feedforward_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.ffn_gate.weight", layer.mlp.gate_proj.weight.detach().float().numpy())
        w.add_tensor(f"{p}.ffn_up.weight", layer.mlp.up_proj.weight.detach().float().numpy())
        w.add_tensor(f"{p}.ffn_down.weight", layer.mlp.down_proj.weight.detach().float().numpy())
        w.add_tensor(f"{p}.post_ffw_norm.weight", layer.post_feedforward_layernorm.weight.detach().float().numpy())
        w.add_tensor(f"{p}.layer_output_scale.weight", layer.layer_scalar.detach().float().numpy())

        if cfg.hidden_size_per_layer_input > 0:
            w.add_tensor(f"{p}.inp_gate.weight", layer.per_layer_input_gate.weight.detach().float().numpy())
            w.add_tensor(f"{p}.proj.weight", layer.per_layer_projection.weight.detach().float().numpy())
            w.add_tensor(f"{p}.post_norm.weight", layer.post_per_layer_input_norm.weight.detach().float().numpy())

        if cfg.enable_moe_block:
            w.add_tensor(f"{p}.ffn_gate_inp.weight", layer.router.proj.weight.detach().float().numpy())
            w.add_tensor(f"{p}.ffn_gate_inp.scale", layer.router.scale.detach().float().numpy())
            w.add_tensor(f"{p}.pre_ffw_norm_2.weight", layer.pre_feedforward_layernorm_2.weight.detach().float().numpy())
            w.add_tensor(f"{p}.post_ffw_norm_1.weight", layer.post_feedforward_layernorm_1.weight.detach().float().numpy())
            w.add_tensor(f"{p}.post_ffw_norm_2.weight", layer.post_feedforward_layernorm_2.weight.detach().float().numpy())
            w.add_tensor(f"{p}.ffn_gate_up_exps.weight", layer.experts.gate_up_proj.detach().float().numpy())
            w.add_tensor(f"{p}.ffn_down_exps.weight", layer.experts.down_proj.detach().float().numpy())
            w.add_tensor(f"{p}.ffn_down_exps.scale", layer.router.per_expert_scale.detach().float().numpy())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def quantize_gguf(src_f32: Path, dst: Path, qtype: str) -> None:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    proc = subprocess.run(
        [str(LLAMA_QUANTIZE), str(src_f32), str(dst), qtype],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"llama-quantize failed for {qtype}")


def run_rust_gguf_logits(gguf_path: Path, token_ids: list[int], device: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out_bin = Path(td) / "rust_logits.bin"
        proc = subprocess.run(
            [
                str(RUST_BIN), "verify",
                "--model", str(gguf_path),
                "--input-ids", ",".join(str(x) for x in token_ids),
                "--device", device,
                "--out-logits", str(out_bin),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print("RUST STDERR:\n", proc.stderr)
            raise RuntimeError(f"Rust verify failed on {gguf_path.name} ({device})")
        all_logits = np.fromfile(out_bin, dtype=np.float32).reshape(len(token_ids), VOCAB_SIZE)
        return all_logits[-1]


def build_gguf_dummy_models() -> dict[str, Gemma4ForConditionalGeneration]:
    models = {}

    # E2B: hidden=256 (divisible by QK_K=256), PLE, KV sharing, double_wide_mlp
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
            attention_k_eq_v=False,
            enable_moe_block=False,
            tie_word_embeddings=True,
            pad_token_id=PAD_ID,
            bos_token_id=BOS_ID,
            eos_token_id=EOS_ID,
        ),
        vision_config=None,
        audio_config=None,
    )
    torch.manual_seed(2001)
    m_e2b = Gemma4ForConditionalGeneration(e2b_cfg).eval()
    models["gemma4_e2b"] = m_e2b

    # E4B: hidden=256, PLE, KV sharing, non-double-wide MLP, num_kv_heads=2
    e4b_cfg = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=VOCAB_SIZE,
            vocab_size_per_layer_input=VOCAB_SIZE,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            global_head_dim=128,
            hidden_size_per_layer_input=64,
            num_kv_shared_layers=2,
            use_double_wide_mlp=False,
            sliding_window=8,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            final_logit_softcapping=30.0,
            attention_k_eq_v=False,
            enable_moe_block=False,
            tie_word_embeddings=True,
            pad_token_id=PAD_ID,
            bos_token_id=BOS_ID,
            eos_token_id=EOS_ID,
        ),
        vision_config=None,
        audio_config=None,
    )
    torch.manual_seed(2002)
    m_e4b = Gemma4ForConditionalGeneration(e4b_cfg).eval()
    models["gemma4_e4b"] = m_e4b

    # 26B-A4B: MoE (8 experts, top-2) + attention_k_eq_v + global_kv_heads=1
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
            use_double_wide_mlp=False,
            sliding_window=8,
            layer_types=["sliding_attention", "full_attention"],
            final_logit_softcapping=30.0,
            attention_k_eq_v=True,
            enable_moe_block=True,
            num_experts=8,
            top_k_experts=2,
            moe_intermediate_size=256,
            tie_word_embeddings=True,
            pad_token_id=PAD_ID,
            bos_token_id=BOS_ID,
            eos_token_id=EOS_ID,
        ),
        vision_config=None,
        audio_config=None,
    )
    torch.manual_seed(2003)
    m_moe = Gemma4ForConditionalGeneration(moe_cfg).eval()
    models["gemma4_26b_a4b"] = m_moe

    # Randomize non-trivial buffers/weights cleanly
    for idx, m in enumerate(models.values()):
        g = torch.Generator().manual_seed(3000 + idx)
        with torch.no_grad():
            for name, p in m.named_parameters():
                if "norm" in name or name.endswith(".scale") or "per_expert_scale" in name:
                    p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
                else:
                    p.copy_(0.04 * torch.randn(p.shape, generator=g))
            for name, b in m.named_buffers():
                if name.endswith("layer_scalar"):
                    b.copy_(torch.tensor([0.9 + 0.2 * torch.rand(1, generator=g).item()]))
            m.tie_weights()

    return models


def main() -> None:
    GGUF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    token_ids = [BOS_ID, 12, 45, 78, 23, 91, 7]
    quant_formats = ["F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_K_M"]

    models = build_gguf_dummy_models()
    for name, model in models.items():
        print(f"\n=== Cross-validating GGUF {name} against llama.cpp ===")
        f32_path = GGUF_OUT_DIR / f"{name}-F32.gguf"
        export_gemma4_to_gguf(model, f32_path)

        for qtype in quant_formats:
            if qtype == "F32":
                gguf_path = f32_path
            else:
                gguf_path = GGUF_OUT_DIR / f"{name}-{qtype}.gguf"
                quantize_gguf(f32_path, gguf_path, qtype)

            ref_llama = get_llama_cpp_logits(gguf_path, token_ids)

            # llama.cpp uses a 16-bit LUT for ggml_gelu (~2e-3 delta on F32/F16),
            # converts activations to BF16 in vec_dot_bf16, and quantizes activations to
            # Q8_K/Q8_0 on-the-fly for Q8_0/Q4_0/Q4_K_M (whereas gemma4-rs keeps F32 activations).
            if qtype in ("F32", "F16"):
                tol, min_cos = 5e-3, 0.9999
            elif qtype == "BF16":
                tol, min_cos = 6e-2, 0.9995
            elif qtype == "Q8_0":
                tol, min_cos = 0.15, 0.998
            else:
                tol, min_cos = 0.35, 0.990

            for dev in ("cpu", "gpu"):
                got_rust = run_rust_gguf_logits(gguf_path, token_ids, dev)
                max_abs = float(np.max(np.abs(ref_llama - got_rust)))
                mean_abs = float(np.mean(np.abs(ref_llama - got_rust)))
                cos_sim = float(
                    np.dot(ref_llama, got_rust)
                    / (np.linalg.norm(ref_llama) * np.linalg.norm(got_rust) + 1e-12)
                )
                top1_match = int(np.argmax(ref_llama)) == int(np.argmax(got_rust))
                ok = max_abs < tol and cos_sim > min_cos and top1_match
                status = "PASS" if ok else "FAIL"
                print(
                    f"  [{status}] {qtype:6s} ({dev})  max_abs={max_abs:.2e}  "
                    f"mean_abs={mean_abs:.2e}  cos={cos_sim:.6f}  top1_match={top1_match}"
                )
                if not ok:
                    raise AssertionError(
                        f"Mismatch on {name} {qtype} ({dev}): max_abs={max_abs}, cos={cos_sim}, top1={top1_match}"
                    )

    print("\nALL GGUF CROSS-VALIDATION CHECKS AGAINST LLAMA.CPP PASSED (F32, F16, BF16, Q8_0, Q4_0, Q4_K_M)!")


if __name__ == "__main__":
    main()
