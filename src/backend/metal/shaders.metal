#include <metal_stdlib>
using namespace metal;

inline float f16_bits_to_f32(ushort h) {
    return float(as_type<half>(h));
}

inline float bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline ushort read_u16(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint read_u32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline void get_scale_min_k4(int j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float apply_act(float g, uint mode) {
    if (mode == 0u) {
        const float c = 0.7978845608028654f;
        return 0.5f * g * (1.0f + tanh(c * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + exp(-g));
}

inline float dot_quant_simd(
    device const float* xrow,
    device const uchar* wrow,
    uint K,
    uint qtype,
    uint tid
) {
    float sum = 0.0f;
    if (qtype == 0u) {
        device const float* wf = (device const float*)wrow;
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], wf[j], sum);
        }
    } else if (qtype == 1u) {
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], f16_bits_to_f32(read_u16(wrow + j * 2u)), sum);
        }
    } else if (qtype == 30u) {
        for (uint j = tid; j < K; j += 32u) {
            sum = fma(xrow[j], bf16_bits_to_f32(read_u16(wrow + j * 2u)), sum);
        }
    } else if (qtype == 2u) {
        uint nb = K >> 5;
        uint grp = tid >> 2;
        uint lane4 = (tid & 3u) * 4u;
        for (uint b = grp; b < nb; b += 8u) {
            device const uchar* blk = wrow + size_t(b) * 18u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar q = blk[2u + lane4 + j];
                bs = fma(xb[lane4 + j],       float(int(q & 0xFu) - 8), bs);
                bs = fma(xb[16u + lane4 + j], float(int(q >> 4)   - 8), bs);
            }
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 8u) {
        uint nb = K >> 5;
        uint grp = tid >> 3;
        uint lane4 = (tid & 7u) * 4u;
        for (uint b = grp; b < nb; b += 4u) {
            device const uchar* blk = wrow + size_t(b) * 34u;
            float d = f16_bits_to_f32(read_u16(blk));
            device const float* xb = xrow + size_t(b) * 32u;
            device const char* qs = (device const char*)(blk + 2u + lane4);
            float bs = fma(xb[lane4 + 0u], float(qs[0]),
                       fma(xb[lane4 + 1u], float(qs[1]),
                       fma(xb[lane4 + 2u], float(qs[2]),
                           xb[lane4 + 3u] * float(qs[3]))));
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 3u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 20u;
            float d = f16_bits_to_f32(read_u16(blk));
            float m = f16_bits_to_f32(read_u16(blk + 2u));
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f, xs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[4u + j];
                bs = fma(xb[j],       float(q & 0xFu), bs);
                bs = fma(xb[16u + j], float(q >> 4),   bs);
                xs += xb[j] + xb[16u + j];
            }
            sum = fma(bs, d, fma(xs, m, sum));
        }
    } else if (qtype == 6u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 22u;
            float d = f16_bits_to_f32(read_u16(blk));
            uint qh = read_u32(blk + 2u);
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[6u + j];
                int lo = int(q & 0xFu) | int(((qh >> j) & 1u) << 4);
                int hi = int(q >> 4)   | int(((qh >> (j + 16u)) & 1u) << 4);
                bs = fma(xb[j],       float(lo - 16), bs);
                bs = fma(xb[16u + j], float(hi - 16), bs);
            }
            sum = fma(bs, d, sum);
        }
    } else if (qtype == 7u) {
        uint nb = K >> 5;
        for (uint b = tid; b < nb; b += 32u) {
            device const uchar* blk = wrow + size_t(b) * 24u;
            float d = f16_bits_to_f32(read_u16(blk));
            float m = f16_bits_to_f32(read_u16(blk + 2u));
            uint qh = read_u32(blk + 4u);
            device const float* xb = xrow + size_t(b) * 32u;
            float bs = 0.0f, xs = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[8u + j];
                int lo = int(q & 0xFu) | int(((qh >> j) & 1u) << 4);
                int hi = int(q >> 4)   | int(((qh >> (j + 16u)) & 1u) << 4);
                bs = fma(xb[j],       float(lo), bs);
                bs = fma(xb[16u + j], float(hi), bs);
                xs += xb[j] + xb[16u + j];
            }
            sum = fma(bs, d, fma(xs, m, sum));
        }
    } else if (qtype == 12u) {
        // Parallelize all 32 simdgroup lanes across the 32-element inner sub-block (`l = tid`).
        uint nb = K >> 8;
        uint l = tid;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 144u;
            float d = f16_bits_to_f32(read_u16(blk));
            float dmin = f16_bits_to_f32(read_u16(blk + 2u));
            device const uchar* sc = blk + 4u;
            device const uchar* qs = blk + 16u;
            device const float* xb = xrow + size_t(b) * 256u;
            int is = 0;
            for (uint g = 0u; g < 4u; ++g) {
                uchar s1, m1, s2, m2;
                get_scale_min_k4(is,     sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                float d1 = d * float(s1), min1 = dmin * float(m1);
                float d2 = d * float(s2), min2 = dmin * float(m2);
                uchar q = qs[g * 32u + l];
                float xl1 = xb[g * 64u + l];
                float xl2 = xb[g * 64u + 32u + l];
                sum = fma(xl1, d1 * float(q & 0xFu) - min1, sum);
                sum = fma(xl2, d2 * float(q >> 4)   - min2, sum);
                is += 2;
            }
        }
    } else if (qtype == 13u) {
        uint nb = K >> 8;
        uint l = tid;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 176u;
            float d = f16_bits_to_f32(read_u16(blk));
            float dmin = f16_bits_to_f32(read_u16(blk + 2u));
            device const uchar* sc = blk + 4u;
            device const uchar* qh = blk + 16u;
            device const uchar* qs = blk + 48u;
            device const float* xb = xrow + size_t(b) * 256u;
            uchar h = qh[l];
            int is = 0;
            uchar u1 = 1u, u2 = 2u;
            for (uint g = 0u; g < 4u; ++g) {
                uchar s1, m1, s2, m2;
                get_scale_min_k4(is,     sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                float d1 = d * float(s1), min1 = dmin * float(m1);
                float d2 = d * float(s2), min2 = dmin * float(m2);
                uchar q = qs[g * 32u + l];
                int v1 = int(q & 0xFu) + ((h & u1) ? 16 : 0);
                int v2 = int(q >> 4)   + ((h & u2) ? 16 : 0);
                float xl1 = xb[g * 64u + l];
                float xl2 = xb[g * 64u + 32u + l];
                sum = fma(xl1, d1 * float(v1) - min1, sum);
                sum = fma(xl2, d2 * float(v2) - min2, sum);
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (qtype == 14u) {
        uint nb = K >> 8;
        uint l = tid;
        uint is = l >> 4;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* blk = wrow + size_t(b) * 210u;
            device const uchar* ql = blk;
            device const uchar* qh = blk + 128u;
            device const char* sc = (device const char*)(blk + 192u);
            float d = f16_bits_to_f32(read_u16(blk + 208u));
            device const float* xb = xrow + size_t(b) * 256u;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint ql_off = half_i * 64u;
                uint qh_off = half_i * 32u;
                uint sc_off = half_i * 8u;
                uint y_off  = half_i * 128u;
                uchar qh_v = qh[qh_off + l];
                int q1 = int((ql[ql_off + l]       & 0xFu) | (((qh_v >> 0) & 3u) << 4)) - 32;
                int q2 = int((ql[ql_off + 32u + l] & 0xFu) | (((qh_v >> 2) & 3u) << 4)) - 32;
                int q3 = int((ql[ql_off + l]       >> 4)   | (((qh_v >> 4) & 3u) << 4)) - 32;
                int q4 = int((ql[ql_off + 32u + l] >> 4)   | (((qh_v >> 6) & 3u) << 4)) - 32;
                sum += d * (float(sc[sc_off + is + 0u]) * float(q1) * xb[y_off + l]
                          + float(sc[sc_off + is + 2u]) * float(q2) * xb[y_off + 32u + l]
                          + float(sc[sc_off + is + 4u]) * float(q3) * xb[y_off + 64u + l]
                          + float(sc[sc_off + is + 6u]) * float(q4) * xb[y_off + 96u + l]);
            }
        }
    }
    return simd_sum(sum);
}

kernel void matvec_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint4& dims  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint N = dims.y, K = dims.z;
    uint row = tgid.x * 4u + tid.y;
    if (row >= N) return;
    device const float* wrow = W + size_t(row) * K;
    float sum = 0.0f;
    for (uint j = tid.x; j < K; j += 32u) {
        sum = fma(X[j], wrow[j], sum);
    }
    sum = simd_sum(sum);
    if (tid.x == 0u) Y[row] = sum;
}

kernel void matmul_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint4& dims  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint M = dims.x, N = dims.y, K = dims.z;
    uint col = gid.x, row = gid.y;
    if (row >= M || col >= N) return;
    device const float* xrow = X + size_t(row) * K;
    device const float* wrow = W + size_t(col) * K;
    float sum = 0.0f;
    for (uint j = 0u; j < K; ++j) {
        sum = fma(xrow[j], wrow[j], sum);
    }
    Y[size_t(row) * N + col] = sum;
}

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint qtype;
    uint row_bytes;
    uint mode;
};

kernel void matvec_quant(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m_idx = tgid.y;
    if (row >= p.N || m_idx >= p.M) return;
    float sum = dot_quant_simd(
        X + size_t(m_idx) * p.K,
        W + size_t(row) * p.row_bytes,
        p.K, p.qtype, tid.x
    );
    if (tid.x == 0u) Y[size_t(m_idx) * p.N + row] = sum;
}

// 8-token tiled weight-reusing Q4_0 GEMM for fast Metal prefill
kernel void matvec_q4_0_batch(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 2;
    uint lane4 = (tid.x & 3u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 8u) {
        device const uchar* blk = wrow + size_t(b) * 18u;
        float d = f16_bits_to_f32(read_u16(blk));
        uchar q0 = blk[2u + lane4 + 0u];
        uchar q1 = blk[2u + lane4 + 1u];
        uchar q2 = blk[2u + lane4 + 2u];
        uchar q3 = blk[2u + lane4 + 3u];
        float l0 = float(int(q0 & 0xFu) - 8), h0 = float(int(q0 >> 4) - 8);
        float l1 = float(int(q1 & 0xFu) - 8), h1 = float(int(q1 >> 4) - 8);
        float l2 = float(int(q2 & 0xFu) - 8), h2 = float(int(q2 >> 4) - 8);
        float l3 = float(int(q3 & 0xFu) - 8), h3 = float(int(q3 >> 4) - 8);
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float bs = fma(xb[0], l0, fma(xb[1], l1, fma(xb[2], l2, fma(xb[3], l3,
                       fma(xb[16], h0, fma(xb[17], h1, fma(xb[18], h2, xb[19] * h3)))))));
            sum[t] = fma(bs, d, sum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float s = simd_sum(sum[t]);
        if (tid.x == 0u) Y[size_t(m0 + t) * p.N + row] = s;
    }
}

// 8-token tiled weight-reusing Q8_0 GEMM for fast Metal prefill
kernel void matvec_q8_0_batch(
    device const float* X   [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant QuantParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);
    uint nb = p.K >> 5;
    uint grp = tid.x >> 3;
    uint lane4 = (tid.x & 7u) * 4u;
    device const uchar* wrow = W + size_t(row) * p.row_bytes;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint b = grp; b < nb; b += 4u) {
        device const uchar* blk = wrow + size_t(b) * 34u;
        float d = f16_bits_to_f32(read_u16(blk));
        device const char* qs = (device const char*)(blk + 2u + lane4);
        float w0 = float(qs[0]), w1 = float(qs[1]), w2 = float(qs[2]), w3 = float(qs[3]);
        size_t boff = size_t(b) * 32u + lane4;
        for (uint t = 0u; t < m_cnt; ++t) {
            device const float* xb = X + size_t(m0 + t) * p.K + boff;
            float bs = fma(xb[0], w0, fma(xb[1], w1, fma(xb[2], w2, xb[3] * w3)));
            sum[t] = fma(bs, d, sum[t]);
        }
    }
    for (uint t = 0u; t < m_cnt; ++t) {
        float s = simd_sum(sum[t]);
        if (tid.x == 0u) Y[size_t(m0 + t) * p.N + row] = s;
    }
}

kernel void mlp_gate_up_geglu(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gate [[buffer(1)]],
    device const uchar* W_up   [[buffer(2)]],
    device float* Out          [[buffer(3)]],
    constant QuantParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m_idx = tgid.y;
    if (row >= p.N || m_idx >= p.M) return;
    device const float* xrow = X + size_t(m_idx) * p.K;
    float g = dot_quant_simd(xrow, W_gate + size_t(row) * p.row_bytes, p.K, p.qtype, tid.x);
    float u = dot_quant_simd(xrow, W_up   + size_t(row) * p.row_bytes, p.K, p.qtype, tid.x);
    if (tid.x == 0u) {
        Out[size_t(m_idx) * p.N + row] = apply_act(g, p.mode) * u;
    }
}

struct MoeParams {
    uint seq_len;
    uint top_k;
    uint moe_inter;
    uint hidden;
    uint qtype;
    uint row_bytes;
    uint mode;
    uint _pad;
    ulong expert_stride;
};

kernel void moe_gate_up_geglu_quant(
    device const float* X      [[buffer(0)]],
    device const uchar* W_gu   [[buffer(1)]],
    device const uint* exp_ids [[buffer(2)]],
    device float* Out_act      [[buffer(3)]],
    constant MoeParams& p      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint r = tgid.x * 4u + tid.y;
    uint k_idx = tgid.y;
    uint t = tgid.z;
    if (r >= p.moe_inter || k_idx >= p.top_k || t >= p.seq_len) return;
    uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
    device const float* xrow = X + size_t(t) * p.hidden;
    device const uchar* w_exp = W_gu + size_t(exp_id) * size_t(p.expert_stride);
    float g = dot_quant_simd(xrow, w_exp + size_t(r) * p.row_bytes, p.hidden, p.qtype, tid.x);
    float u = dot_quant_simd(xrow, w_exp + size_t(r + p.moe_inter) * p.row_bytes, p.hidden, p.qtype, tid.x);
    if (tid.x == 0u) {
        Out_act[(size_t(t) * p.top_k + k_idx) * p.moe_inter + r] = apply_act(g, p.mode) * u;
    }
}

kernel void moe_down_reduce_quant(
    device const float* Act         [[buffer(0)]],
    device const uchar* W_dn        [[buffer(1)]],
    device const uint* exp_ids      [[buffer(2)]],
    device const float* exp_weights [[buffer(3)]],
    device float* Out               [[buffer(4)]],
    constant MoeParams& p           [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint t = tgid.y;
    if (row >= p.hidden || t >= p.seq_len) return;
    float total = 0.0f;
    for (uint k_idx = 0u; k_idx < p.top_k; ++k_idx) {
        uint exp_id = exp_ids[size_t(t) * p.top_k + k_idx];
        device const uchar* wrow = W_dn + size_t(exp_id) * size_t(p.expert_stride) + size_t(row) * p.row_bytes;
        device const float* arow = Act + (size_t(t) * p.top_k + k_idx) * p.moe_inter;
        float val = dot_quant_simd(arow, wrow, p.moe_inter, p.qtype, tid.x);
        if (tid.x == 0u) {
            total = fma(val, exp_weights[size_t(t) * p.top_k + k_idx], total);
        }
    }
    if (tid.x == 0u) {
        Out[size_t(t) * p.hidden + row] = total;
    }
}

struct RmsParams {
    uint rows;
    uint dim;
    float eps;
    uint with_scale;
};

kernel void rmsnorm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    device const float* xrow = X + size_t(tgid) * p.dim;
    device float* yrow = Y + size_t(tgid) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 32u) {
        float v = xrow[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 32u) {
        float v = xrow[i] * inv;
        if (p.with_scale != 0u) v *= W[i];
        yrow[i] = v;
    }
}

kernel void geglu_f32(
    device const float* G [[buffer(0)]],
    device const float* U [[buffer(1)]],
    device float* O       [[buffer(2)]],
    constant uint2& p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.x) return;
    O[gid] = apply_act(G[gid], p.y) * U[gid];
}

kernel void vision_attn_f32(
    device const float* Q      [[buffer(0)]],
    device const float* K      [[buffer(1)]],
    device const float* V      [[buffer(2)]],
    device const uchar* pad    [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant uint4& p          [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint num_patches = p.x, num_heads = p.y, num_kv_heads = p.z, head_dim = p.w;
    uint qi = tgid.x;
    uint h = tgid.y;
    if (qi >= num_patches || h >= num_heads) return;
    uint kvh = h / (num_heads / num_kv_heads);

    device float* o_vec = O + (size_t(qi) * num_heads + h) * head_dim;
    if (pad[qi] != 0u) {
        for (uint d = tid; d < head_dim; d += 32u) o_vec[d] = 0.0f;
        return;
    }

    device const float* q_vec = Q + (size_t(qi) * num_heads + h) * head_dim;
    float q_reg[8];
    float o_reg[8];
    uint n_elems = (head_dim + 31u) / 32u;
    for (uint i = 0u; i < n_elems; ++i) {
        uint d = tid + i * 32u;
        q_reg[i] = (d < head_dim) ? q_vec[d] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < num_patches; ++ki) {
        if (pad[ki] != 0u) continue;
        device const float* k_vec = K + (size_t(ki) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < head_dim) dot = fma(q_reg[i], k_vec[d], dot);
        }
        float s = simd_sum(dot);
        float new_m = max(m_max, s);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float exp_s = exp(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        device const float* v_vec = V + (size_t(ki) * num_kv_heads + kvh) * head_dim;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < head_dim) o_reg[i] = fma(exp_s, v_vec[d], o_reg[i] * exp_old);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0u; i < n_elems; ++i) {
        uint d = tid + i * 32u;
        if (d < head_dim) o_vec[d] = o_reg[i] * inv_l;
    }
}

struct GqaParams {
    uint seq_len;
    uint past_len;
    uint total_kv;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint has_vis_bidir;
    uint kv_ring_cap;
    uint _pad;
};

struct GqaSplitParams {
    uint past_len;
    uint total_kv;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint kv_ring_cap;
    uint num_splits;
};

kernel void gqa_attn_f16(
    device const float* Q      [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* vis_bids [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant GqaParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint h  = tgid.y;
    if (qi >= p.seq_len || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint kvh = h / (p.num_heads / p.num_kv_heads);
    uint q_pos = p.past_len + qi;
    uint hd = p.head_dim;

    device const float* q_vec = Q + (size_t(qi) * p.num_heads + h) * hd;
    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if (p.has_vis_bidir != 1u && ((hd & 3u) == 0u)) {
        uint n_vec = (hd / 4u + 31u) / 32u;
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                float4 qv = ((device const float4*)(q_vec + d0))[0];
                q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
                q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            }
        }
        uint ki_end, ki_start;
        if (p.has_vis_bidir == 2u) {
            ki_end = p.total_kv;
            ki_start = (p.sliding_window > 0u && p.past_len >= p.sliding_window)
                     ? (p.past_len + 1u - p.sliding_window) : 0u;
        } else {
            ki_end = min(q_pos + 1u, p.total_kv);
            ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                     ? (q_pos + 1u - p.sliding_window) : 0u;
        }
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half4* k4 = (device const half4*)(K_cache + kv_off);
            float dot = 0.0f;
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 kv = float4(k4[vi]);
                    dot = fma(q_reg[v * 4u + 0u], kv.x, dot);
                    dot = fma(q_reg[v * 4u + 1u], kv.y, dot);
                    dot = fma(q_reg[v * 4u + 2u], kv.z, dot);
                    dot = fma(q_reg[v * 4u + 3u], kv.w, dot);
                }
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half4* v4 = (device const half4*)(V_cache + kv_off);
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 vv = float4(v4[vi]);
                    o_reg[v * 4u + 0u] = fma(exp_s, vv.x, o_reg[v * 4u + 0u] * exp_old);
                    o_reg[v * 4u + 1u] = fma(exp_s, vv.y, o_reg[v * 4u + 1u] * exp_old);
                    o_reg[v * 4u + 2u] = fma(exp_s, vv.z, o_reg[v * 4u + 2u] * exp_old);
                    o_reg[v * 4u + 3u] = fma(exp_s, vv.w, o_reg[v * 4u + 3u] * exp_old);
                }
            }
        }
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                sm_o[w][d0 + 0u] = o_reg[v * 4u + 0u];
                sm_o[w][d0 + 1u] = o_reg[v * 4u + 1u];
                sm_o[w][d0 + 2u] = o_reg[v * 4u + 2u];
                sm_o[w][d0 + 3u] = o_reg[v * 4u + 3u];
            }
        }
    } else {
        uint n_elems = (hd + 31u) / 32u;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            q_reg[i] = (d < hd) ? q_vec[d] : 0.0f;
        }
        int qb = (p.has_vis_bidir == 1u) ? vis_bids[qi] : -1;
        uint ki_end = (p.has_vis_bidir != 0u) ? p.total_kv : min(q_pos + 1u, p.total_kv);
        uint ki_start;
        if (p.has_vis_bidir == 2u) {
            ki_start = (p.sliding_window > 0u && p.past_len >= p.sliding_window)
                     ? (p.past_len + 1u - p.sliding_window) : 0u;
        } else {
            ki_start = (p.has_vis_bidir == 0u && p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                     ? (q_pos + 1u - p.sliding_window) : 0u;
        }
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            if (p.has_vis_bidir == 1u) {
                bool causal = (ki <= q_pos);
                bool same_block = (qb >= 0 && ki >= p.past_len && qb == vis_bids[ki - p.past_len]);
                uint dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
                bool in_win = (p.sliding_window == 0u) || (dist < p.sliding_window);
                if (!((causal || same_block) && in_win)) continue;
            }
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half* k_vec = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) dot = fma(q_reg[i], float(k_vec[d]), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half* v_vec = V_cache + kv_off;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) o_reg[i] = fma(exp_s, float(v_vec[d]), o_reg[i] * exp_old);
            }
        }
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < hd) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float* o_vec = O + (size_t(qi) * p.num_heads + h) * hd;
        for (uint d = tid; d < hd; d += 32u) {
            float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                      + a2 * sm_o[2][d] + a3 * sm_o[3][d];
            o_vec[d] = acc * inv_l;
        }
    }
}

kernel void gqa_attn_split_f16(
    device const float* Q      [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* split_out    [[buffer(3)]],
    constant GqaSplitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint h  = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint q_pos = p.past_len;
    uint ki_end = min(q_pos + 1u, p.total_kv);
    uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                  ? (q_pos + 1u - p.sliding_window) : 0u;
    uint kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint s_start = ki_start + sp * chunk;
    uint s_end = min(s_start + chunk, ki_end);

    size_t out_stride = size_t(2u + hd);
    device float* sp_dst = split_out + (size_t(h) * p.num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    uint kvh = h / (p.num_heads / p.num_kv_heads);
    device const float* q_vec = Q + size_t(h) * hd;

    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < 16u; ++i) o_reg[i] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if ((hd & 3u) == 0u) {
        uint n_vec = (hd / 4u + 31u) / 32u;
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                float4 qv = ((device const float4*)(q_vec + d0))[0];
                q_reg[v * 4u + 0u] = qv.x; q_reg[v * 4u + 1u] = qv.y;
                q_reg[v * 4u + 2u] = qv.z; q_reg[v * 4u + 3u] = qv.w;
            }
        }
        for (uint ki = s_start + w; ki < s_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half4* k4 = (device const half4*)(K_cache + kv_off);
            float dot = 0.0f;
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 kv = float4(k4[vi]);
                    dot = fma(q_reg[v * 4u + 0u], kv.x, dot);
                    dot = fma(q_reg[v * 4u + 1u], kv.y, dot);
                    dot = fma(q_reg[v * 4u + 2u], kv.z, dot);
                    dot = fma(q_reg[v * 4u + 3u], kv.w, dot);
                }
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half4* v4 = (device const half4*)(V_cache + kv_off);
            for (uint v = 0u; v < n_vec; ++v) {
                uint vi = tid + v * 32u;
                if (vi * 4u < hd) {
                    float4 vv = float4(v4[vi]);
                    o_reg[v * 4u + 0u] = fma(exp_s, vv.x, o_reg[v * 4u + 0u] * exp_old);
                    o_reg[v * 4u + 1u] = fma(exp_s, vv.y, o_reg[v * 4u + 1u] * exp_old);
                    o_reg[v * 4u + 2u] = fma(exp_s, vv.z, o_reg[v * 4u + 2u] * exp_old);
                    o_reg[v * 4u + 3u] = fma(exp_s, vv.w, o_reg[v * 4u + 3u] * exp_old);
                }
            }
        }
        for (uint v = 0u; v < n_vec; ++v) {
            uint d0 = (tid + v * 32u) * 4u;
            if (d0 < hd) {
                sm_o[w][d0 + 0u] = o_reg[v * 4u + 0u];
                sm_o[w][d0 + 1u] = o_reg[v * 4u + 1u];
                sm_o[w][d0 + 2u] = o_reg[v * 4u + 2u];
                sm_o[w][d0 + 3u] = o_reg[v * 4u + 3u];
            }
        }
    } else {
        uint n_elems = (hd + 31u) / 32u;
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            q_reg[i] = (d < hd) ? q_vec[d] : 0.0f;
        }
        for (uint ki = s_start + w; ki < s_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * hd;
            device const half* k_vec = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) dot = fma(q_reg[i], float(k_vec[d]), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const half* v_vec = V_cache + kv_off;
            for (uint i = 0u; i < n_elems; ++i) {
                uint d = tid + i * 32u;
                if (d < hd) o_reg[i] = fma(exp_s, float(v_vec[d]), o_reg[i] * exp_old);
            }
        }
        for (uint i = 0u; i < n_elems; ++i) {
            uint d = tid + i * 32u;
            if (d < hd) sm_o[w][d] = o_reg[i];
        }
    }

    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (uint d = tid; d < hd; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}

kernel void gqa_attn_reduce_f32(
    device const float* split_out [[buffer(0)]],
    device float* O               [[buffer(1)]],
    constant uint4& p             [[buffer(2)]],
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint num_heads = p.x, hd = p.y, num_splits = p.z;
    if (h >= num_heads) return;

    size_t stride = size_t(2u + hd);
    device const float* base = split_out + size_t(h) * num_splits * stride;

    threadgroup float sm_alpha[64];
    threadgroup float sm_inv_l;

    if (tid == 0u) {
        float g_m = -1e30f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            device const float* sp_p = base + size_t(sp) * stride;
            if (sp_p[1] > 0.0f) g_m = max(g_m, sp_p[0]);
        }
        float g_l = 0.0f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            device const float* sp_p = base + size_t(sp) * stride;
            float sl = sp_p[1];
            float a = (sl > 0.0f) ? exp(sp_p[0] - g_m) : 0.0f;
            sm_alpha[sp] = a;
            g_l += sl * a;
        }
        sm_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_l = sm_inv_l;
    device float* o_vec = O + size_t(h) * hd;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < num_splits; ++sp) {
            float a = sm_alpha[sp];
            if (a != 0.0f) {
                acc = fma(a, base[size_t(sp) * stride + 2u + d], acc);
            }
        }
        o_vec[d] = acc * inv_l;
    }
}

// Q8_0 GQA attention (standard 34-byte GGML Q8_0 blocks, head_dim % 32 == 0, head_dim <= 512).
kernel void gqa_attn_q8_0(
    device const float* Q      [[buffer(0)]],
    device const uchar* K_cache [[buffer(1)]],
    device const uchar* V_cache [[buffer(2)]],
    device const int* vis_bids [[buffer(3)]],
    device float* O            [[buffer(4)]],
    constant GqaParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint h  = tgid.y;
    if (qi >= p.seq_len || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint nb  = hd >> 5u;
    size_t head_bytes = size_t(nb) * 34u;
    uint kvh = h / (p.num_heads / p.num_kv_heads);
    uint q_pos = p.past_len + qi;

    device const float* q_vec = Q + (size_t(qi) * p.num_heads + h) * hd;
    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < nb; ++i) {
        q_reg[i] = q_vec[i * 32u + tid];
        o_reg[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    if (p.has_vis_bidir == 1u) {
        int qb = vis_bids[qi];
        for (uint ki = w; ki < p.total_kv; ki += 4u) {
            bool causal = (ki <= q_pos);
            bool same_block = (qb >= 0 && ki >= p.past_len && qb == vis_bids[ki - p.past_len]);
            uint dist = (q_pos >= ki) ? (q_pos - ki) : (ki - q_pos);
            bool in_win = (p.sliding_window == 0u) || (dist < p.sliding_window);
            if (!((causal || same_block) && in_win)) continue;

            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * head_bytes;
            device const uchar* k_blk = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = k_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                dot = fma(q_reg[i], d_sc * float(as_type<char>(b[2u + tid])), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const uchar* v_blk = V_cache + kv_off;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = v_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                o_reg[i] = fma(exp_s * d_sc, float(as_type<char>(b[2u + tid])), o_reg[i] * exp_old);
            }
        }
    } else {
        uint ki_end, ki_start;
        if (p.has_vis_bidir == 2u) {
            ki_end = p.total_kv;
            ki_start = (p.sliding_window > 0u && p.past_len >= p.sliding_window)
                     ? (p.past_len + 1u - p.sliding_window) : 0u;
        } else {
            ki_end = min(q_pos + 1u, p.total_kv);
            ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                     ? (q_pos + 1u - p.sliding_window) : 0u;
        }
        for (uint ki = ki_start + w; ki < ki_end; ki += 4u) {
            uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
            size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * head_bytes;
            device const uchar* k_blk = K_cache + kv_off;
            float dot = 0.0f;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = k_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                dot = fma(q_reg[i], d_sc * float(as_type<char>(b[2u + tid])), dot);
            }
            float s = simd_sum(dot);
            float new_m = max(m_max, s);
            float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
            float exp_s   = exp(s - new_m);
            l_sum = l_sum * exp_old + exp_s;
            m_max = new_m;

            device const uchar* v_blk = V_cache + kv_off;
            for (uint i = 0u; i < nb; ++i) {
                device const uchar* b = v_blk + size_t(i) * 34u;
                float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
                o_reg[i] = fma(exp_s * d_sc, float(as_type<char>(b[2u + tid])), o_reg[i] * exp_old);
            }
        }
    }

    for (uint i = 0u; i < nb; ++i) {
        sm_o[w][i * 32u + tid] = o_reg[i];
    }
    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float* o_vec = O + (size_t(qi) * p.num_heads + h) * hd;
        for (uint d = tid; d < hd; d += 32u) {
            float acc = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                      + a2 * sm_o[2][d] + a3 * sm_o[3][d];
            o_vec[d] = acc * inv_l;
        }
    }
}

kernel void gqa_attn_split_q8_0(
    device const float* Q       [[buffer(0)]],
    device const uchar* K_cache [[buffer(1)]],
    device const uchar* V_cache [[buffer(2)]],
    device float* split_out     [[buffer(3)]],
    constant GqaSplitParams& p  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint h  = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) return;

    uint tid = lid.x;
    uint w   = lid.y;
    uint hd  = p.head_dim;
    uint nb  = hd >> 5u;
    size_t head_bytes = size_t(nb) * 34u;
    uint q_pos = p.past_len;
    uint ki_end = min(q_pos + 1u, p.total_kv);
    uint ki_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                  ? (q_pos + 1u - p.sliding_window) : 0u;
    uint kv_len = (ki_end > ki_start) ? (ki_end - ki_start) : 0u;
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint s_start = ki_start + sp * chunk;
    uint s_end = min(s_start + chunk, ki_end);

    size_t out_stride = size_t(2u + hd);
    device float* sp_dst = split_out + (size_t(h) * p.num_splits + sp) * out_stride;

    if (s_start >= s_end) {
        if (w == 0u && tid == 0u) {
            sp_dst[0] = -1e30f;
            sp_dst[1] = 0.0f;
        }
        return;
    }

    uint kvh = h / (p.num_heads / p.num_kv_heads);
    device const float* q_vec = Q + size_t(h) * hd;

    float q_reg[16];
    float o_reg[16];
    for (uint i = 0u; i < nb; ++i) {
        q_reg[i] = q_vec[i * 32u + tid];
        o_reg[i] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];

    for (uint ki = s_start + w; ki < s_end; ki += 4u) {
        uint slot = (p.kv_ring_cap > 0u) ? (ki % p.kv_ring_cap) : ki;
        size_t kv_off = (size_t(slot) * p.num_kv_heads + kvh) * head_bytes;
        device const uchar* k_blk = K_cache + kv_off;
        float dot = 0.0f;
        for (uint i = 0u; i < nb; ++i) {
            device const uchar* b = k_blk + size_t(i) * 34u;
            float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
            dot = fma(q_reg[i], d_sc * float(as_type<char>(b[2u + tid])), dot);
        }
        float s = simd_sum(dot);
        float new_m = max(m_max, s);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float exp_s   = exp(s - new_m);
        l_sum = l_sum * exp_old + exp_s;
        m_max = new_m;

        device const uchar* v_blk = V_cache + kv_off;
        for (uint i = 0u; i < nb; ++i) {
            device const uchar* b = v_blk + size_t(i) * 34u;
            float d_sc = f16_bits_to_f32(ushort(b[0]) | (ushort(b[1]) << 8));
            o_reg[i] = fma(exp_s * d_sc, float(as_type<char>(b[2u + tid])), o_reg[i] * exp_old);
        }
    }

    for (uint i = 0u; i < nb; ++i) {
        sm_o[w][i * 32u + tid] = o_reg[i];
    }
    if (tid == 0u) {
        sm_m[w] = m_max;
        sm_l[w] = l_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w == 0u) {
        float g_m = -1e30f;
        for (uint j = 0u; j < 4u; ++j) {
            if (sm_l[j] > 0.0f) g_m = max(g_m, sm_m[j]);
        }
        float a0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - g_m) : 0.0f;
        float a1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - g_m) : 0.0f;
        float a2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - g_m) : 0.0f;
        float a3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - g_m) : 0.0f;
        float g_l = sm_l[0] * a0 + sm_l[1] * a1 + sm_l[2] * a2 + sm_l[3] * a3;
        if (tid == 0u) {
            sp_dst[0] = g_m;
            sp_dst[1] = g_l;
        }
        for (uint d = tid; d < hd; d += 32u) {
            sp_dst[2u + d] = a0 * sm_o[0][d] + a1 * sm_o[1][d]
                           + a2 * sm_o[2][d] + a3 * sm_o[3][d];
        }
    }
}
