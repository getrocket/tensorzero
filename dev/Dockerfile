# Runs the gateway and the UI from a mounted checkout during development: Rust + watchexec for auto-reloading
# `cargo run -p gateway` and building the `tensorzero-node` binding, Node 24 and pnpm for the UI dev server.
# Release images come from `crates/gateway/Dockerfile` and `ui/Dockerfile`.
FROM rust:1.94.0-trixie

RUN apt-get update && apt-get install -y clang libc++-dev wget && \
    curl -fsSL https://deb.nodesource.com/setup_24.x | bash - && \
    apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/* && \
    npm install -g pnpm@10.33.0

ARG WATCHEXEC_VERSION=2.9.1
RUN arch="$(dpkg --print-architecture)" && \
    case "$arch" in \
        arm64) triple="aarch64-unknown-linux-gnu" ;; \
        amd64) triple="x86_64-unknown-linux-gnu" ;; \
        *) echo "Unsupported architecture: $arch" >&2; exit 1 ;; \
    esac && \
    curl -fsSL "https://github.com/watchexec/watchexec/releases/download/v${WATCHEXEC_VERSION}/watchexec-${WATCHEXEC_VERSION}-${triple}.deb" -o /tmp/watchexec.deb && \
    dpkg -i /tmp/watchexec.deb && \
    rm /tmp/watchexec.deb

RUN rustup component add clippy rustfmt

WORKDIR /tensorzero
