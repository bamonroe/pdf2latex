# The review desk (docs/architecture.md#review-desk): one Rust binary. The sets and the page are
# bind-mounted (compose.yaml), so a new set or a changed page needs no rebuild.
FROM rust:1-slim-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo test --release && cargo build --release

FROM debian:bookworm-slim
COPY --from=builder /src/target/release/reviewdesk /usr/local/bin/reviewdesk
ENTRYPOINT ["/usr/local/bin/reviewdesk"]
