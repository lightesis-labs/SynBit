# One box for every contender: Debian 12 with Rust, Go, Python and SynBit, so
# Rust, Go and SynBit run on the same OS, libraries, CPU and card.
# From the project root:
#   docker build -f bench/benchgame/Dockerfile -t synbit-benchgame .
#   docker run --rm --gpus all -v "${PWD}/results:/results" synbit-benchgame
# Debian, not Alpine: the NVIDIA driver needs glibc (docs/DOCKER.md).
ARG DEBIAN=bookworm
ARG GO_VERSION=1
FROM golang:${GO_VERSION}-${DEBIAN} AS go

FROM rust:1-${DEBIAN}
COPY --from=go /usr/local/go /usr/local/go
ENV PATH=/usr/local/go/bin:$PATH
# GMP (pidigits: Rust rug and Go cgo link the same libgmp), PCRE (regex-redux:
# Rust pcre2-sys uses PCRE2, Go go-pcre uses PCRE) and the SynBit runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-numpy \
        libgmp-dev libmpfr-dev libmpc-dev m4 pkg-config libpcre2-dev libpcre3-dev \
    && rm -rf /var/lib/apt/lists/*

# SynBit core, built the same way as the project's own image.
WORKDIR /opt/synbit
COPY rust rust
RUN cargo build --release --locked --lib --manifest-path rust/Cargo.toml
ENV SYNBIT_CORE_LIBRARY=/opt/synbit/rust/target/release/libsynbit_core.so \
    PYTHONDONTWRITEBYTECODE=1
COPY synbit synbit

# The official Rust and Go programs, unchanged. The site builds for its own
# CPU (target-cpu=ivybridge, GOAMD64=v2); here both get this machine's CPU.
ARG PROGRAMS="binarytrees fannkuchredux fasta knucleotide mandelbrot nbody pidigits regexredux revcomp spectralnorm"
COPY bench/benchgame/rust bench/benchgame/rust
RUN RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path bench/benchgame/rust/Cargo.toml \
    && mkdir -p bin \
    && for p in $PROGRAMS; do cp bench/benchgame/rust/target/release/$p bin/rust-$p; done
COPY bench/benchgame/go bench/benchgame/go
RUN cd bench/benchgame/go && go mod tidy \
    && for p in $PROGRAMS; do GOAMD64=v3 go build -o /opt/synbit/bin/go-$p ./$p || exit 1; done
# Go fannkuch-redux #3 hard-codes GOMAXPROCS(4) (the site's quad core). A side
# variant that only changes that number to 16 shows what Go does on all cores here.
RUN cd bench/benchgame/go && mkdir fannkuch16 \
    && sed 's/GOMAXPROCS(4)/GOMAXPROCS(16)/' fannkuchredux/main.go > fannkuch16/main.go \
    && grep -q 'GOMAXPROCS(16)' fannkuch16/main.go \
    && GOAMD64=v3 go build -o /opt/synbit/bin/go16-fannkuchredux ./fannkuch16 && rm -r fannkuch16

COPY bench/benchgame bench/benchgame
CMD ["python3", "bench/benchgame/run.py", "--out", "/results"]
