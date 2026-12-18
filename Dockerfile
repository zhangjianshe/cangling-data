# syntax=docker/dockerfile:1
# Multi-stage Dockerfile for cangling-data (amd64 & arm64, based on cangling gdal-base)
# Local build:
#   DOCKER_BUILDKIT=1 docker build -t harbor.cangling.cn:22002/cangling/cangling-data:latest .
# Run single/batch preprocessing:
#   docker run --rm --gpus all -v /data:/data harbor.cangling.cn:22002/cangling/cangling-data:latest run -i /data/raw -o /data/out --target-crs EPSG:4490
# Run as distributed worker:
#   docker run -d --gpus all -e GF_COORDINATOR_URL=http://catalog:7605 -e GF_WORKER_AUTH_TOKEN=... harbor.cangling.cn:22002/cangling/cangling-data:latest

ARG GDAL_BASE_IMAGE=harbor.cangling.cn:22002/cangling/gdal-base:v4.2.37
FROM ${GDAL_BASE_IMAGE} AS builder

ARG RUST_TOOLCHAIN=stable
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    clang \
    curl \
    git \
    libclang-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    PKG_CONFIG_PATH=/usr/local/lib/pkgconfig

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" \
    && rustc --version && cargo --version

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked --bin cangling-data \
    && cp /src/target/release/cangling-data /usr/local/bin/cangling-data

# Export stage used by CI native amd64/arm64 builders to extract the compiled binary
FROM scratch AS export
COPY --from=builder /usr/local/bin/cangling-data /cangling-data

FROM ${GDAL_BASE_IMAGE} AS runtime
ARG APP_VERSION=dev
LABEL org.opencontainers.image.title="cangling-data" \
      org.opencontainers.image.version="${APP_VERSION}"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libvulkan1 \
    mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /app --create-home app \
    && mkdir -p /app/work /data \
    && chown -R app:app /app /data

COPY --from=builder /usr/local/bin/cangling-data /usr/local/bin/cangling-data

ENV GF_WORKER_DIR=/app/work \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

USER app
WORKDIR /app
VOLUME ["/data", "/app/work"]

ENTRYPOINT ["cangling-data"]
CMD []
