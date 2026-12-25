FROM gaem-toolchain:latest AS builder

WORKDIR /workspace/gaem
COPY Cargo.toml Cargo.lock ./
COPY data ./data
COPY crates ./crates
COPY web ./web

# Build native Rust authoritative server + WASM client
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/workspace/gaem/target \
    cargo build --release -p gaem-server && \
    cp /workspace/gaem/target/release/gaem-server /tmp/gaem-server && \
    cargo build --profile wasm-release --target wasm32-unknown-unknown -p gaem-web && \
    wasm-bindgen --target web --no-typescript --out-dir /workspace/gaem/web/pkg \
      /workspace/gaem/target/wasm32-unknown-unknown/wasm-release/gaem_web.wasm && \
    wasm-opt -Oz --mvp-features \
      --enable-mutable-globals \
      --enable-sign-ext \
      --enable-nontrapping-float-to-int \
      --enable-bulk-memory \
      --enable-reference-types \
      --enable-multivalue \
      /workspace/gaem/web/pkg/gaem_web_bg.wasm \
      -o /workspace/gaem/web/pkg/gaem_web_bg.wasm && \
    cargo build --profile wasm-release --target wasm32-unknown-unknown -p gaem-audio-worklet && \
    wasm-opt -Oz --mvp-features \
      --enable-mutable-globals \
      --enable-sign-ext \
      --enable-nontrapping-float-to-int \
      --enable-bulk-memory \
      --enable-reference-types \
      --enable-multivalue \
      /workspace/gaem/target/wasm32-unknown-unknown/wasm-release/gaem_audio_worklet.wasm \
      -o /workspace/gaem/web/pkg/gaem_audio_worklet.wasm && \
    BUILD_VER="$(sha256sum /workspace/gaem/web/pkg/gaem_web_bg.wasm /workspace/gaem/web/pkg/gaem_web.js /workspace/gaem/web/pkg/gaem_audio_worklet.wasm /workspace/gaem/web/main.js /workspace/gaem/web/style.css /workspace/gaem/web/audio-worklet.js /workspace/gaem/web/manifest.webmanifest | sha256sum | cut -c1-12)" && \
    sed -i "s/__GAEM_BUILD_VER__/${BUILD_VER}/g" /workspace/gaem/web/index.html /workspace/gaem/web/main.js && \
    echo "Stamped GAEM asset version: ${BUILD_VER}"

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY --from=builder /tmp/gaem-server /app/gaem-server
COPY --from=builder /workspace/gaem/web /app/web
COPY --from=builder /workspace/gaem/data /app/data

ENV GAEM_BIND=0.0.0.0:8080 \
    GAEM_STATIC_DIR=/app/web \
    GAEM_DB_PATH=/data/gaem.db \
    RUST_LOG=gaem_server=info

EXPOSE 8080
VOLUME ["/data"]
CMD ["/app/gaem-server"]
