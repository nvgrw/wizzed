FROM wizzed-toolchain:latest AS builder

WORKDIR /workspace/wizzed
COPY Cargo.toml Cargo.lock ./
COPY data ./data
COPY crates ./crates
COPY web ./web

# Build native Rust authoritative server + WASM client
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/workspace/wizzed/target \
    cargo build --release -p wizzed-server && \
    cp /workspace/wizzed/target/release/wizzed-server /tmp/wizzed-server && \
    cargo build --profile wasm-release --target wasm32-unknown-unknown -p wizzed-web && \
    wasm-bindgen --target web --no-typescript --out-dir /workspace/wizzed/web/pkg \
      /workspace/wizzed/target/wasm32-unknown-unknown/wasm-release/wizzed_web.wasm && \
    wasm-opt -Oz --mvp-features \
      --enable-mutable-globals \
      --enable-sign-ext \
      --enable-nontrapping-float-to-int \
      --enable-bulk-memory \
      --enable-reference-types \
      --enable-multivalue \
      /workspace/wizzed/web/pkg/wizzed_web_bg.wasm \
      -o /workspace/wizzed/web/pkg/wizzed_web_bg.wasm && \
    cargo build --profile wasm-release --target wasm32-unknown-unknown -p wizzed-audio-worklet && \
    wasm-opt -Oz --mvp-features \
      --enable-mutable-globals \
      --enable-sign-ext \
      --enable-nontrapping-float-to-int \
      --enable-bulk-memory \
      --enable-reference-types \
      --enable-multivalue \
      /workspace/wizzed/target/wasm32-unknown-unknown/wasm-release/wizzed_audio_worklet.wasm \
      -o /workspace/wizzed/web/pkg/wizzed_audio_worklet.wasm && \
    BUILD_VER="$(sha256sum /workspace/wizzed/web/pkg/wizzed_web_bg.wasm /workspace/wizzed/web/pkg/wizzed_web.js /workspace/wizzed/web/pkg/wizzed_audio_worklet.wasm /workspace/wizzed/web/main.js /workspace/wizzed/web/style.css /workspace/wizzed/web/audio-worklet.js /workspace/wizzed/web/manifest.webmanifest | sha256sum | cut -c1-12)" && \
    sed -i "s/__WIZZED_BUILD_VER__/${BUILD_VER}/g" /workspace/wizzed/web/index.html /workspace/wizzed/web/main.js && \
    echo "Stamped WIZZED asset version: ${BUILD_VER}"

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY --from=builder /tmp/wizzed-server /app/wizzed-server
COPY --from=builder /workspace/wizzed/web /app/web
COPY --from=builder /workspace/wizzed/data /app/data

ENV WIZZED_BIND=0.0.0.0:8080 \
    WIZZED_STATIC_DIR=/app/web \
    WIZZED_DB_PATH=/data/wizzed.db \
    RUST_LOG=wizzed_server=info

EXPOSE 8080
VOLUME ["/data"]
CMD ["/app/wizzed-server"]
