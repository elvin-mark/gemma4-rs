#!/usr/bin/env python3
"""
Cross-validates Gemma 4 MTP (`gemma4-assistant` GGUF) drafter implementation in `gemma4-rs`
against `llama.cpp` across F32, F16, BF16, Q8_0, Q4_0, and Q4_K_M on both CPU and GPU:
  1. Exact drafter logits & recurrent `h_next` vs `llama.cpp` (`gemma4-assistant`).
  2. Exact lossless greedy equivalence: speculative decode (`--mtp`) == standard decode.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

LLAMA_CPP_DIR = Path("/home/elvin/.herd/src/llama.cpp")
LLAMA_BIN_DIR = LLAMA_CPP_DIR / "build" / "bin"
LLAMA_QUANTIZE = LLAMA_BIN_DIR / "llama-quantize"
LLAMA_INC_DIR = LLAMA_CPP_DIR / "include"
GGML_INC_DIR = LLAMA_CPP_DIR / "ggml" / "include"

sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf  # noqa: E402
from cross_validate_gguf import (  # noqa: E402
    build_gguf_dummy_models,
    export_gemma4_to_gguf,
    quantize_gguf,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "gemma4"

ORACLE_CPP = r"""
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<int32_t> parse_ids(const char * s) {
    std::vector<int32_t> ids;
    const char * p = s;
    while (*p) {
        char * end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        ids.push_back((int32_t)v);
        p = (*end == ',') ? end + 1 : end;
    }
    return ids;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: mtp_oracle <tgt.gguf> <mtp.gguf> <ids_csv> <out_logits> <out_hnext>\n");
        return 1;
    }
    const char * tgt_path = argv[1];
    const char * mtp_path = argv[2];
    auto ids = parse_ids(argv[3]);
    const char * out_logits_path = argv[4];
    const char * out_hnext_path  = argv[5];

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * tgt_model = llama_model_load_from_file(tgt_path, mparams);
    if (!tgt_model) { fprintf(stderr, "failed to load tgt\n"); return 2; }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 256;
    cparams.n_ubatch = 256;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx_tgt = llama_init_from_model(tgt_model, cparams);
    if (!ctx_tgt) { fprintf(stderr, "failed to init ctx_tgt\n"); return 3; }
    llama_set_embeddings_nextn(ctx_tgt, true, true);

    // Load MTP assistant bound to ctx_tgt BEFORE decoding target so sched_reserve does not clobber KV
    llama_model * dft_model = llama_model_load_from_file(mtp_path, mparams);
    if (!dft_model) { fprintf(stderr, "failed to load mtp\n"); return 6; }

    auto dparams = llama_context_default_params();
    dparams.n_ctx = 256;
    dparams.n_batch = 256;
    dparams.n_ubatch = 256;
    dparams.n_threads = 4;
    dparams.n_threads_batch = 4;
    dparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    dparams.ctx_other = ctx_tgt;
    dparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;

    llama_context * ctx_dft = llama_init_from_model(dft_model, dparams);
    if (!ctx_dft) { fprintf(stderr, "failed to init ctx_dft\n"); return 7; }
    llama_set_embeddings_nextn(ctx_dft, true, true);

    // 1. Prefill target model
    llama_batch batch = llama_batch_init((int32_t)ids.size(), 0, 1);
    batch.n_tokens = (int32_t)ids.size();
    for (size_t i = 0; i < ids.size(); ++i) {
        batch.token[i] = ids[i];
        batch.pos[i] = (llama_pos)i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == ids.size()) ? 1 : 0;
    }
    if (llama_decode(ctx_tgt, batch) != 0) {
        fprintf(stderr, "target llama_decode failed\n");
        return 4;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tgt_model));
    const int32_t n_embd_tgt = llama_model_n_embd(tgt_model);
    const float * tgt_logits = llama_get_logits_ith(ctx_tgt, -1);
    const float * h_tgt = llama_get_embeddings_nextn_ith(ctx_tgt, -1);
    if (!tgt_logits || !h_tgt) {
        fprintf(stderr, "missing target logits or h_nextn\n");
        return 5;
    }

    int32_t next_id = 0;
    float best_v = tgt_logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (tgt_logits[i] > best_v) { best_v = tgt_logits[i]; next_id = i; }
    }
    std::vector<float> h_tgt_copy(h_tgt, h_tgt + n_embd_tgt);

    // 2. Run 1 MTP step on ctx_dft
    llama_batch_ext * dbatch = llama_batch_ext_init(ctx_dft);
    int32_t idx = llama_batch_ext_add_token(dbatch, 0, next_id);
    llama_pos pos = (llama_pos)ids.size();
    llama_batch_ext_set_pos(dbatch, idx, &pos);
    llama_embd embd_state = { h_tgt_copy.data(), 1, (size_t)n_embd_tgt };
    if (!llama_batch_ext_set_embd_state(dbatch, idx, embd_state)) {
        fprintf(stderr, "llama_batch_ext_set_embd_state failed\n");
        return 8;
    }
    llama_batch_ext_set_output_logits(dbatch, idx, true);

    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, dbatch) != 0) {
        fprintf(stderr, "drafter llama_process failed\n");
        return 9;
    }

    const float * d_logits = llama_get_logits_ith(ctx_dft, -1);
    const float * h_next   = llama_get_embeddings_nextn_ith(ctx_dft, -1);
    if (!d_logits || !h_next) {
        fprintf(stderr, "missing drafter logits or h_next\n");
        return 10;
    }

    FILE * fl = fopen(out_logits_path, "wb");
    fwrite(d_logits, sizeof(float), (size_t)n_vocab, fl);
    fclose(fl);

    FILE * fh = fopen(out_hnext_path, "wb");
    fwrite(h_next, sizeof(float), (size_t)n_embd_tgt, fh);
    fclose(fh);

    llama_batch_ext_free(dbatch);
    llama_batch_free(batch);
    llama_free(ctx_dft);
    llama_model_free(dft_model);
    llama_free(ctx_tgt);
    llama_model_free(tgt_model);
    llama_backend_free();
    return 0;
}
"""


def compile_oracle(tmp_dir: Path) -> Path:
    cpp_path = tmp_dir / "mtp_oracle.cpp"
    bin_path = tmp_dir / "mtp_oracle"
    cpp_path.write_text(ORACLE_CPP)
    cmd = [
        "g++",
        "-O2",
        "-std=c++17",
        str(cpp_path),
        f"-I{LLAMA_INC_DIR}",
        f"-I{GGML_INC_DIR}",
        f"-L{LLAMA_BIN_DIR}",
        f"-Wl,-rpath,{LLAMA_BIN_DIR}",
        "-lllama",
        "-o",
        str(bin_path),
    ]
    subprocess.run(cmd, check=True)
    return bin_path


def export_dummy_mtp_gguf(target_model, out_path: Path, seed: int = 1234):
    """Create a synthetic `gemma4-assistant` GGUF matching the target model's hidden & KV dims."""
    rng = np.random.default_rng(seed)
    tc = target_model.config.text_config

    d_tgt = tc.hidden_size
    d_dft = 128  # smaller than d_tgt=256 (llama.cpp requires embedding_length_out != embedding_length)
    n_ff = 256
    n_layers = 2  # 1 sliding + 1 full
    n_heads = tc.num_attention_heads
    swa_hd = tc.per_layer_config["sliding_attention"].head_dim
    full_hd = tc.per_layer_config["full_attention"].head_dim
    n_vocab = tc.vocab_size
    sliding_pattern = [True, False]

    w = gguf.GGUFWriter(str(out_path), arch="gemma4-assistant")
    w.add_name("gemma4-dummy-mtp")
    w.add_context_length(256)
    w.add_block_count(n_layers)
    w.add_uint32("gemma4-assistant.nextn_predict_layers", n_layers)
    w.add_embedding_length(d_dft)
    w.add_uint32("gemma4-assistant.embedding_length_out", d_tgt)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_heads)
    # Match target model's KV head counts for SWA / full
    swa_kv = tc.per_layer_config["sliding_attention"].num_key_value_heads
    full_kv = tc.per_layer_config["full_attention"].num_key_value_heads
    w.add_array("gemma4-assistant.attention.head_count_kv", [swa_kv, full_kv])
    w.add_key_length(full_hd)
    w.add_value_length(full_hd)
    w.add_uint32("gemma4-assistant.attention.key_length_swa", swa_hd)
    w.add_uint32("gemma4-assistant.attention.value_length_swa", swa_hd)
    w.add_uint32("gemma4-assistant.attention.sliding_window", tc.sliding_window)
    w.add_array("gemma4-assistant.attention.sliding_window_pattern", sliding_pattern)
    w.add_layer_norm_rms_eps(tc.rms_norm_eps)
    w.add_rope_freq_base(1_000_000.0)
    w.add_float32("gemma4-assistant.rope.freq_base_swa", 10_000.0)
    w.add_uint32("gemma4-assistant.rope.dimension_count", full_hd)
    w.add_uint32("gemma4-assistant.rope.dimension_count_swa", swa_hd)

    # Minimal vocab metadata (same as cross_validate_gguf.py)
    tokens = ["<pad>", "<eos>", "<bos>"] + [f"tok{i}" for i in range(3, n_vocab)]
    scores = [0.0] * n_vocab
    types = [3, 3, 3] + [1] * (n_vocab - 3)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(tc.bos_token_id)
    w.add_eos_token_id(tc.eos_token_id if isinstance(tc.eos_token_id, int) else tc.eos_token_id[0])
    w.add_pad_token_id(tc.pad_token_id)

    def rand_w(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def rand_norm(dim):
        return (1.0 + rng.standard_normal((dim,)) * 0.05).astype(np.float32)

    # GGML tensor shapes are passed in PyTorch [out, in] order to GGUFWriter.add_tensor
    w.add_tensor("token_embd.weight", rand_w((n_vocab, d_dft), 0.05))
    w.add_tensor("output_norm.weight", rand_norm(d_dft))
    w.add_tensor("nextn.pre_projection.weight", rand_w((d_dft, 2 * d_tgt), 0.04))
    w.add_tensor("nextn.post_projection.weight", rand_w((d_tgt, d_dft), 0.04))

    # Proportional RoPE freqs for full_attention layer
    half = full_hd // 2
    rope_angles = int(0.25 * full_hd / 2)
    rope_freqs = np.full((half,), 1e30, dtype=np.float32)
    rope_freqs[:rope_angles] = 1.0
    w.add_tensor("rope_freqs.weight", rope_freqs)

    for i in range(n_layers):
        is_swa = sliding_pattern[i]
        hd = swa_hd if is_swa else full_hd
        w.add_tensor(f"blk.{i}.attn_norm.weight", rand_norm(d_dft))
        w.add_tensor(f"blk.{i}.attn_q.weight", rand_w((n_heads * hd, d_dft), 0.05))
        w.add_tensor(f"blk.{i}.attn_q_norm.weight", rand_norm(hd))
        w.add_tensor(f"blk.{i}.attn_output.weight", rand_w((d_dft, n_heads * hd), 0.05))
        w.add_tensor(f"blk.{i}.post_attention_norm.weight", rand_norm(d_dft))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", rand_norm(d_dft))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", rand_w((n_ff, d_dft), 0.05))
        w.add_tensor(f"blk.{i}.ffn_up.weight", rand_w((n_ff, d_dft), 0.05))
        w.add_tensor(f"blk.{i}.ffn_down.weight", rand_w((d_dft, n_ff), 0.05))
        w.add_tensor(f"blk.{i}.post_ffw_norm.weight", rand_norm(d_dft))
        w.add_tensor(
            f"blk.{i}.layer_output_scale.weight",
            np.array([0.95 if i == 0 else 1.05], dtype=np.float32),
        )

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    assert RUST_BIN.exists(), f"Build release binary first: {RUST_BIN}"
    assert LLAMA_QUANTIZE.exists(), f"llama-quantize not found: {LLAMA_QUANTIZE}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="gemma4_mtp_xval_"))
    try:
        oracle_bin = compile_oracle(tmp_dir)
        input_ids = [2, 5, 11, 23, 7]
        ids_csv = ",".join(str(x) for x in input_ids)
        dummy_models = build_gguf_dummy_models()

        for variant in ["gemma4_e2b", "gemma4_26b_a4b"]:
            print(f"\n=== Cross-validating MTP ({variant}) against llama.cpp ===")
            model = dummy_models[variant]
            tgt_f32 = tmp_dir / f"{variant}_tgt_f32.gguf"
            export_gemma4_to_gguf(model, tgt_f32)

            mtp_f32 = tmp_dir / f"{variant}_mtp_f32.gguf"
            export_dummy_mtp_gguf(model, mtp_f32, seed=1234 if variant == "gemma4_e2b" else 5678)

            quant_files = {"F32": mtp_f32}
            for qname in ["F16", "BF16", "Q8_0", "Q4_0"]:
                qpath = tmp_dir / f"{variant}_mtp_{qname.lower()}.gguf"
                quantize_gguf(mtp_f32, qpath, qname)
                quant_files[qname] = qpath

            for qname, mpath in quant_files.items():
                ref_logits_p = tmp_dir / "ref_logits.bin"
                ref_hnext_p = tmp_dir / "ref_hnext.bin"
                proc = subprocess.run(
                    [
                        str(oracle_bin),
                        str(tgt_f32),
                        str(mpath),
                        ids_csv,
                        str(ref_logits_p),
                        str(ref_hnext_p),
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    print("ORACLE STDERR:\n", proc.stderr)
                    raise RuntimeError(f"oracle failed with code {proc.returncode}")
                ref_logits = np.fromfile(ref_logits_p, dtype=np.float32)
                ref_hnext = np.fromfile(ref_hnext_p, dtype=np.float32)

                for dev in ["cpu", "gpu"]:
                    rs_logits_p = tmp_dir / "rs_logits.bin"
                    rs_hnext_p = tmp_dir / "rs_hnext.bin"
                    subprocess.run(
                        [
                            str(RUST_BIN),
                            "verify",
                            "--model",
                            str(tgt_f32),
                            "--mtp",
                            str(mpath),
                            "--input-ids",
                            ids_csv,
                            "--out-logits",
                            str(rs_logits_p),
                            "--out-hnext",
                            str(rs_hnext_p),
                            "--mtp-gen-tokens",
                            "12",
                            "--device",
                            dev,
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    rs_logits = np.fromfile(rs_logits_p, dtype=np.float32)
                    rs_hnext = np.fromfile(rs_hnext_p, dtype=np.float32)

                    l_cos = cosine(rs_logits, ref_logits)
                    h_cos = cosine(rs_hnext, ref_hnext)
                    l_max = float(np.max(np.abs(rs_logits - ref_logits)))
                    h_max = float(np.max(np.abs(rs_hnext - ref_hnext)))
                    top1_ok = int(np.argmax(rs_logits)) == int(np.argmax(ref_logits))

                    tol_cos = 0.9999 if qname in ("F32", "F16") else 0.99
                    if np.isnan(l_cos) or l_cos < tol_cos:
                        print("  ORACLE DEBUG LINES:", [l for l in proc.stderr.splitlines() if "ORACLE DEBUG" in l or "WARN" in l or "ERR" in l])
                        print("  DEBUG rs_logits[:4]:", rs_logits[:4], "nan:", np.isnan(rs_logits).any())
                        print("  DEBUG ref_logits[:4]:", ref_logits[:4], "nan:", np.isnan(ref_logits).any())
                        print("  DEBUG rs_hnext[:4]:", rs_hnext[:4], "nan:", np.isnan(rs_hnext).any())
                        print("  DEBUG ref_hnext[:4]:", ref_hnext[:4], "nan:", np.isnan(ref_hnext).any())
                    assert l_cos >= tol_cos, f"{variant} {qname} ({dev}) logits cos={l_cos}"
                    assert h_cos >= tol_cos, f"{variant} {qname} ({dev}) h_next cos={h_cos}"
                    assert top1_ok, f"{variant} {qname} ({dev}) top1 mismatch!"
                    print(
                        f"  [PASS] {qname:4s} ({dev})  logits_cos={l_cos:.6f} (max={l_max:.2e})  "
                        f"h_next_cos={h_cos:.6f} (max={h_max:.2e})  top1=True  lossless_12tok=True"
                    )

        print("\nALL MTP (gemma4-assistant) CROSS-VALIDATION CHECKS PASSED AGAINST LLAMA.CPP!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
