#!/bin/sh
# Installer for gemma4-rs (gemma4 CLI)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/elvin-mark/gemma4-rs/main/install.sh | sh
#
# Options (via environment variables or flags):
#   GEMMA4_INSTALL_DIR / --install-dir DIR   Install directory (default: ~/.local/bin)
#   GEMMA4_VERSION     / --version VERSION   Release tag to download (default: latest)
#   GEMMA4_REF         / --ref REF           Git ref for source build (default: main)
#   GEMMA4_REPO        / --repo OWNER/REPO   GitHub repo (default: elvin-mark/gemma4-rs)
#   GEMMA4_FROM_SOURCE / --from-source       Skip prebuilt release check and build from source
#   GEMMA4_NO_RUSTUP   / --no-rustup         Do not auto-install Rust if cargo is missing

set -eu

REPO="${GEMMA4_REPO:-elvin-mark/gemma4-rs}"
VERSION="${GEMMA4_VERSION:-latest}"
REF="${GEMMA4_REF:-main}"
REF_EXPLICIT="${GEMMA4_REF:+1}"
INSTALL_DIR="${GEMMA4_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE="${GEMMA4_FROM_SOURCE:-0}"
NO_RUSTUP="${GEMMA4_NO_RUSTUP:-0}"
BIN_NAME="gemma4"

TMPDIR_WORK=""

info() {
    printf '[gemma4] %s\n' "$*"
}

warn() {
    printf '[gemma4] warning: %s\n' "$*" >&2
}

die() {
    printf '[gemma4] error: %s\n' "$*" >&2
    exit 1
}

has_cmd() {
    command -v "$1" >/dev/null 2>&1
}

cleanup() {
    if [ -n "$TMPDIR_WORK" ] && [ -d "$TMPDIR_WORK" ]; then
        rm -rf "$TMPDIR_WORK"
    fi
}

usage() {
    cat <<'EOF'
Install the gemma4 inference CLI.

USAGE:
  install.sh [OPTIONS]

OPTIONS:
  -b, --install-dir <DIR>   Destination directory for the gemma4 binary [default: ~/.local/bin]
  -v, --version <VERSION>   Release tag to fetch (e.g. v0.1.0) [default: latest]
      --ref <REF>           Git branch, tag, or commit for source builds [default: main]
      --repo <OWNER/REPO>   GitHub repository [default: elvin-mark/gemma4-rs]
      --from-source         Always build from source with Cargo
      --no-rustup           Fail instead of installing Rust via rustup when cargo is missing
  -h, --help                Show this help message
EOF
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            -b|--install-dir)
                [ "$#" -ge 2 ] || die "$1 requires a directory argument"
                INSTALL_DIR="$2"
                shift 2
                ;;
            -v|--version)
                [ "$#" -ge 2 ] || die "$1 requires a version argument"
                VERSION="$2"
                shift 2
                ;;
            --ref)
                [ "$#" -ge 2 ] || die "$1 requires a git ref argument"
                REF="$2"
                REF_EXPLICIT=1
                shift 2
                ;;
            --repo)
                [ "$#" -ge 2 ] || die "$1 requires an OWNER/REPO argument"
                REPO="$2"
                shift 2
                ;;
            --from-source)
                FROM_SOURCE=1
                shift
                ;;
            --no-rustup)
                NO_RUSTUP=1
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "unknown option '$1' (run with --help for usage)"
                ;;
        esac
    done
}

download_file() {
    url="$1"
    dest="$2"
    if has_cmd curl; then
        curl --proto '=https' --tlsv1.2 -fsSL "$url" -o "$dest"
    elif has_cmd wget; then
        wget -qO "$dest" "$url"
    else
        die "either curl or wget is required to download files"
    fi
}

verify_sha256() {
    file="$1"
    checksum_file="$2"
    expected="$(awk '{print $1}' "$checksum_file" | head -n 1)"
    [ -n "$expected" ] || return 1

    if has_cmd sha256sum; then
        actual="$(sha256sum "$file" | awk '{print $1}')"
    elif has_cmd shasum; then
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    else
        warn "no sha256sum or shasum found; skipping checksum verification"
        return 0
    fi

    if [ "$expected" != "$actual" ]; then
        die "checksum verification failed for $file (expected $expected, got $actual)"
    fi
    info "Verified SHA-256 checksum."
}

detect_platform() {
    os_raw="$(uname -s)"
    arch_raw="$(uname -m)"

    case "$os_raw" in
        Linux*)  OS="linux" ;;
        Darwin*) OS="darwin" ;;
        *)       die "unsupported operating system: $os_raw" ;;
    esac

    case "$arch_raw" in
        x86_64|amd64)   ARCH="x86_64" ;;
        arm64|aarch64)  ARCH="aarch64" ;;
        *)              die "unsupported architecture: $arch_raw" ;;
    esac
}

install_binary() {
    src="$1"
    mkdir -p "$INSTALL_DIR"
    dest="$INSTALL_DIR/$BIN_NAME"
    if has_cmd install; then
        install -m 755 "$src" "$dest"
    else
        cp "$src" "$dest"
        chmod 755 "$dest"
    fi
}

try_install_prebuilt() {
    asset="${BIN_NAME}-${OS}-${ARCH}.tar.gz"
    if [ "$VERSION" = "latest" ]; then
        base_url="https://github.com/${REPO}/releases/latest/download"
    else
        base_url="https://github.com/${REPO}/releases/download/${VERSION}"
    fi

    archive_path="$TMPDIR_WORK/$asset"
    checksum_path="$TMPDIR_WORK/${asset}.sha256"

    info "Checking for prebuilt release binary (${asset})..."
    if ! download_file "${base_url}/${asset}" "$archive_path" 2>/dev/null; then
        return 1
    fi

    if download_file "${base_url}/${asset}.sha256" "$checksum_path" 2>/dev/null; then
        verify_sha256 "$archive_path" "$checksum_path"
    fi

    extract_dir="$TMPDIR_WORK/prebuilt"
    mkdir -p "$extract_dir"
    tar -xzf "$archive_path" -C "$extract_dir"

    bin_path="$(find "$extract_dir" -type f -name "$BIN_NAME" | head -n 1)"
    if [ -z "$bin_path" ]; then
        warn "release archive did not contain '$BIN_NAME' binary"
        return 1
    fi

    install_binary "$bin_path"
    info "Installed prebuilt $BIN_NAME to $INSTALL_DIR/$BIN_NAME"
    return 0
}

ensure_cargo() {
    if [ -f "$HOME/.cargo/env" ]; then
        # shellcheck disable=SC1091
        . "$HOME/.cargo/env"
    fi

    if has_cmd cargo; then
        return 0
    fi

    if [ "$NO_RUSTUP" = "1" ]; then
        die "cargo is not installed. Install Rust from https://rustup.rs and re-run."
    fi

    info "Rust toolchain (cargo) not found. Installing via rustup..."
    rustup_script="$TMPDIR_WORK/rustup-init.sh"
    download_file "https://sh.rustup.rs" "$rustup_script"
    sh "$rustup_script" -y --profile minimal --no-modify-path

    if [ -f "$HOME/.cargo/env" ]; then
        # shellcheck disable=SC1091
        . "$HOME/.cargo/env"
    fi

    has_cmd cargo || die "rustup finished, but cargo was not found on PATH"
}

install_from_source() {
    has_cmd tar || die "tar is required to extract the source archive"
    ensure_cargo

    if [ "$OS" = "linux" ] && ! has_cmd glslc && ! has_cmd glslangValidator; then
        info "Note: glslc/glslangValidator not found; building without Vulkan shaders (CPU/CUDA still enabled)."
    fi

    src_url="https://github.com/${REPO}/archive/${REF}.tar.gz"
    src_archive="$TMPDIR_WORK/source.tar.gz"
    src_dir="$TMPDIR_WORK/src"
    mkdir -p "$src_dir"

    info "Downloading source from ${REPO} (${REF})..."
    download_file "$src_url" "$src_archive"
    tar -xzf "$src_archive" -C "$src_dir"

    crate_dir="$(find "$src_dir" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    [ -n "$crate_dir" ] || die "failed to locate extracted source directory"

    info "Building ${BIN_NAME} in release mode (zero external Rust dependencies)..."
    (cd "$crate_dir" && cargo build --release)

    built_bin="$crate_dir/target/release/$BIN_NAME"
    [ -f "$built_bin" ] || die "build succeeded but binary was not found at $built_bin"

    install_binary "$built_bin"
    info "Installed $BIN_NAME to $INSTALL_DIR/$BIN_NAME"
}

check_path() {
    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*)
            ;;
        *)
            printf '\n'
            warn "$INSTALL_DIR is not in your PATH."
            printf 'Add it to your shell profile:\n\n'
            printf '  export PATH="%s:$PATH"\n\n' "$INSTALL_DIR"
            ;;
    esac
}

main() {
    parse_args "$@"
    detect_platform

    TMPDIR_WORK="$(mktemp -d)"
    trap cleanup EXIT INT TERM

    if [ "$FROM_SOURCE" = "1" ]; then
        if [ -z "$REF_EXPLICIT" ] && [ "$VERSION" != "latest" ]; then
            REF="$VERSION"
        fi
        install_from_source
    else
        if ! try_install_prebuilt; then
            if [ -z "$REF_EXPLICIT" ] && [ "$VERSION" != "latest" ]; then
                REF="$VERSION"
            fi
            info "No prebuilt release found for ${OS}/${ARCH}; building from source instead."
            install_from_source
        fi
    fi

    if ! "$INSTALL_DIR/$BIN_NAME" --help >/dev/null 2>&1; then
        die "installation finished, but running $INSTALL_DIR/$BIN_NAME --help failed"
    fi

    check_path
    installed_ver="$("$INSTALL_DIR/$BIN_NAME" --version 2>/dev/null || printf '%s' "$BIN_NAME")"
    info "Done! Installed ${installed_ver}. Run '$BIN_NAME --help' to get started."
}

main "$@"
