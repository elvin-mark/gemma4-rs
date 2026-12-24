# Multi-stage production Dockerfile for gemma4-rs (CPU SIMD + Vulkan GPU compute)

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
# Stage 2: Minimal runtime image with Vulkan GPU & CPU support
# ------------------------------------------------------------------------------
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libvulkan1 \
        mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system gemma \
    && useradd --system --gid gemma --groups video --create-home gemma

COPY --from=builder /app/target/release/gemma4 /usr/local/bin/gemma4

USER gemma
WORKDIR /home/gemma

EXPOSE 8080

ENTRYPOINT ["gemma4"]
CMD ["--help"]
