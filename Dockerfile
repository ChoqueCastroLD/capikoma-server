# Capikoma server for Linux hosts (Coolify, Docker). The library is mounted at /data.
# Every page is one PSD made and edited with Capishot (docs/psd-unico.md). The pipeline scripts ship in the image
# (/opt/capikoma/pipeline); Capishot is a separate project, so its Linux build (with the `ai` feature) and the model
# weights live in the library: /data/tools/capishot-cli, /data/ai-models. Debian trixie: Capishot needs glibc 2.39.
# The small layout model of `measure detect` (pipeline/psd/layout.py, onnxruntime on the CPU) is downloaded into
# /data/ai-models at its first use, not baked in here: it lives with the library's other weights and survives images.
FROM rust:1-trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src src
# (the studio's rules of translating: the guide includes them, the pipeline reads them)
COPY pipeline/psd/translating.md pipeline/psd/english.txt pipeline/psd/
# (the outside agents' DeepSeek block, the app's file: Capibot reads the same)
COPY native/app/src/agent_blocks native/app/src/agent_blocks
# (the version a deploy ships, said by the server's health report)
COPY native/app/VERSION native/app/VERSION
COPY site site
RUN cargo build --release --locked
# (the server's own Manga LaMa worker on its processor, the PCs' worker loop: cpuworker.rs starts it)
COPY worker worker
RUN cd worker && cargo build --release --locked -p capikoma-cpu-worker

# the Bun server (server-ts): its packages, its Prisma client, its database's SQL files (scripts/start.sh starts it)
FROM oven/bun:1 AS ts
WORKDIR /ts
COPY server-ts/package.json server-ts/bun.lock ./
RUN bun install --frozen-lockfile
COPY server-ts/prisma prisma
COPY server-ts/prisma.config.ts server-ts/tsconfig.json ./
COPY server-ts/src src
COPY server-ts/migrations migrations
RUN bunx prisma generate

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libssl3t64 \
       python3 python3-pil python3-numpy python3-opencv python3-yaml python3-fonttools python3-pip \
    # (pip tried again and again: a download cut mid-way failed three deploys in a row on 2026-12-01, the machine busy)
    && for i in 1 2 3 4 5 6; do pip install --retries 10 --timeout 120 --no-cache-dir --break-system-packages anthropic 'brotli>=1.2' onnxruntime pyclipper shapely six tqdm && break; [ $i = 6 ] && exit 1; sleep 10; done \
    && for i in 1 2 3 4 5 6; do pip install --retries 10 --timeout 120 --no-cache-dir --break-system-packages --no-deps --ignore-requires-python rapidocr-onnxruntime==1.4.4 && break; [ $i = 6 ] && exit 1; sleep 10; done \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 capikoma
COPY --from=build /src/target/release/capikoma /usr/local/bin/capikoma
COPY --from=build /src/worker/target/release/capikoma-cpu-worker /usr/local/bin/capikoma-cpu-worker
COPY pipeline /opt/capikoma/pipeline
COPY --from=ts /usr/local/bin/bun /usr/local/bin/bun
COPY --from=ts /ts /opt/capikoma/server-ts
COPY scripts/start.sh /usr/local/bin/capikoma-start
USER capikoma
# MANGAS_DIR stands for D:/biblioteca (the font paths the typesetter writes); Capishot finds fonts by family name in
# $XDG_DATA_HOME/fonts (links to /data/fuentes, kept by pipeline/psd/fonts.py) and its AI weights in /data/ai-models.
ENV CAPIKOMA_BIND=0.0.0.0:7878 CAPIKOMA_ROOT=/data CAPIKOMA_CONFIG=/data/capikoma.toml RUST_LOG=info \
    MANGAS_DIR=/data CAPISHOT_CLI=/data/tools/capishot-cli XDG_DATA_HOME=/data/.xdg \
    PHOTOCRAFT_AI_MODELS=/data/ai-models CAPISHOT_LAMA_WEIGHTS=/data/ai-models/manga-lama-f16.safetensors
EXPOSE 7878
CMD ["capikoma-start"]
