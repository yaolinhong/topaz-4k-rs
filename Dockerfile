# Stage 1: Build static-minimal Rust single binary (~1.5 MB)
FROM rust:1.86-bookworm AS builder

WORKDIR /build
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo build --release

# Stage 2: Minimal Ubuntu runtime with Topaz Video AI Linux kernel (zero Python)
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PORT=9878 \
    TOPAZ_WORK_ROOT=/app \
    TVAI_MODEL_DIR=/opt/TopazVideoAIBETA/models \
    TVAI_MODEL_DATA_DIR=/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libgomp1 \
      libglib2.0-0 \
      libgl1 \
      libegl1 \
      libx11-6 \
      libxcb1 \
      libxext6 \
      libsm6 \
      libvulkan1 \
      libdrm2 \
      libva2 \
      libva-drm2 \
      libxkbcommon0 \
      libdbus-1-3 \
      libfontconfig1 \
      libfreetype6 \
      libgssapi-krb5-2 \
      libnuma1 \
      libopengl0 \
      libxrender1 \
      libxrandr2 \
      libxi6 \
      libxfixes3 \
      libxkbcommon-x11-0 \
      libxcb-cursor0 \
      libxcb-icccm4 \
      libxcb-image0 \
      libxcb-keysyms1 \
      libxcb-randr0 \
      libxcb-render-util0 \
      libxcb-shape0 \
      libxcb-xinerama0 \
      libxcb-xkb1 \
      ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/*

# Install official Topaz Video AI Linux .deb (place local .deb or pass URL at build time)
ARG TOPAZ_DEB_FILE=topaz-video.deb
COPY ${TOPAZ_DEB_FILE} /tmp/topaz-video.deb
RUN apt-get update \
    && (apt-get install -y --no-install-recommends /tmp/topaz-video.deb \
        || (dpkg --force-depends -i /tmp/topaz-video.deb && apt-get -f install -y --no-install-recommends || true)) \
    && rm -f /tmp/topaz-video.deb \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/topaz-4k /usr/local/bin/topaz-4k

WORKDIR /app
RUN mkdir -p /models /auth /app/.web_uploads /app/.web_outputs

EXPOSE 9878
VOLUME ["/models", "/auth", "/app/.web_uploads", "/app/.web_outputs"]
ENTRYPOINT ["/usr/local/bin/topaz-4k"]
CMD ["serve", "--host", "0.0.0.0", "--port", "9878", "--root", "/app"]
