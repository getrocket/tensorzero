# Runs the gateway and the UI from a mounted checkout during development: Rust for `cargo run -p gateway` and the
# `tensorzero-node` binding, Node 24 and pnpm for the UI dev server. Release images come from
# `crates/gateway/Dockerfile` and `ui/Dockerfile`.
FROM rust:1.94.0-trixie

RUN apt-get update && apt-get install -y clang libc++-dev wget && \
    curl -fsSL https://deb.nodesource.com/setup_24.x | bash - && \
    apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/* && \
    npm install -g pnpm@10.33.0

WORKDIR /tensorzero
