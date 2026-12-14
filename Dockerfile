# SynBit on Linux: core library, synbit-server and the `synbit` command, prebuilt.
# Debian, not Alpine: the NVIDIA driver needs glibc (docs/DOCKER.md).
#   docker build -t synbit .
#   docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e SYNBIT_TOKEN=<secret> synbit
# AMD/Intel cards use Vulkan; --build-arg VULKAN=0 leaves those drivers out.
ARG DEBIAN=bookworm

FROM rust:1-${DEBIAN} AS build
WORKDIR /src
COPY rust rust
COPY server server
RUN cargo build --release --locked --lib --manifest-path rust/Cargo.toml \
    && cargo build --release --locked --manifest-path server/Cargo.toml

FROM debian:${DEBIAN}-slim
ARG VULKAN=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-numpy \
    && { [ "$VULKAN" = 0 ] || apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers; } \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/rust/target/release/libsynbit_core.so /opt/synbit/lib/
COPY --from=build /src/server/target/release/synbit-server /usr/local/bin/
COPY synbit /opt/synbit/python/synbit
COPY docker/serve.sh /usr/local/bin/synbit-serve
COPY docker/synbit.sh /usr/local/bin/synbit
COPY docker/compile.py /usr/local/bin/synbit-compile
COPY docker/example /opt/synbit/example
# Scripts checked out on Windows may carry CR line ends, which sh and env reject.
RUN sed -i 's/\r$//' /usr/local/bin/synbit-serve /usr/local/bin/synbit /usr/local/bin/synbit-compile \
    && chmod 0755 /usr/local/bin/synbit-serve /usr/local/bin/synbit /usr/local/bin/synbit-compile
ENV SYNBIT_CORE_LIBRARY=/opt/synbit/lib/libsynbit_core.so \
    PYTHONPATH=/opt/synbit/python \
    PYTHONDONTWRITEBYTECODE=1
# The example the server answers until a folder is mounted on /data.
RUN mkdir /data && python3 /opt/synbit/example/make.py /data
RUN useradd --uid 10001 --no-create-home synbit
USER synbit
WORKDIR /data
EXPOSE 8080
CMD ["synbit-serve"]
