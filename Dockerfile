# Multi-stage, multi-target production Dockerfile for gemma4-rs
#
# Targets:
#   - runtime (default) : CPU SIMD + Vulkan GPU compute (AMD/Intel via /dev/dri)
#   - cpu               : Minimal CPU-only image (AVX2/NEON SIMD, no GPU drivers)
#   - cuda              : NVIDIA CUDA (NVRTC) + CPU SIMD (via --gpus all)
#
# Examples:
#   docker build -t gemma4-rs .
#   docker build --target cpu -t gemma4-rs:cpu .
#   docker build --target cuda -t gemma4-rs:cuda .

# ------------------------------------------------------------------------------
# Stage 1: Build release binary & compile GLSL compute shaders to SPIR-V
# ------------------------------------------------------------------------------
FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        glslang-tools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY Cargo.toml Cargo.lock build.rs ./
COPY shaders ./shaders
COPY src ./src

RUN cargo build --release --locked

# ------------------------------------------------------------------------------
# Target: cpu — Minimal CPU-only runtime image (AVX2/NEON SIMD)
# ------------------------------------------------------------------------------
FROM debian:bookworm-slim AS cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system gemma \
    && useradd --system --gid gemma --create-home gemma

COPY --from=builder /app/target/release/gemma4 /usr/local/bin/gemma4

USER gemma
WORKDIR /home/gemma

EXPOSE 8080

ENTRYPOINT ["gemma4"]
CMD ["--help"]

# ------------------------------------------------------------------------------
# Target: cuda — NVIDIA CUDA (NVRTC) + CPU runtime image
# ------------------------------------------------------------------------------
FROM nvidia/cuda:12.6.3-base-ubuntu24.04 AS cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        cuda-nvrtc-12-6 \
    && ldconfig \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system gemma \
    && useradd --system --gid gemma --create-home gemma

COPY --from=builder /app/target/release/gemma4 /usr/local/bin/gemma4

USER gemma
WORKDIR /home/gemma

EXPOSE 8080

ENTRYPOINT ["gemma4"]
CMD ["--help"]

# ------------------------------------------------------------------------------
# Target: runtime (default) — CPU + Vulkan GPU runtime image
# ------------------------------------------------------------------------------
FROM cpu AS runtime

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
        libvulkan1 \
        mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && usermod -aG video,render gemma

USER gemma
