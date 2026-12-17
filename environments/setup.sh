#!/usr/bin/env bash
set -euo pipefail
usage() {
    cat <<'TEXT'
usage: bash environments/setup.sh [analysis] [cpu] [gpu] [meep] [openems] [memtier]

Prepare what tools/run_study.py needs, inside software/ of this clone. With no
argument every part but memtier is prepared. Each part can be run again.

  analysis  Python 3.11 with environments/plotting.txt
  cpu       the public rfx revisions of environments/rfx-revisions.tsv as
            software/rfx-<name>, and Python 3.11 with environments/rfx-cpu.txt
  gpu       the same revisions, and Python 3.11 with environments/rfx-gpu.txt
            (JAX for CUDA 12; needs an NVIDIA driver)
  meep      the same revisions (a pole-fitting helper is read from one), and
            micromamba with environments/meep.yml
  openems   the tutorial checkout software/openEMS; openEMS and CSXCAD with
            their Python bindings must already be installed, see
            environments/openems.md
  memtier   memkind 1.14.0 with libmemtier, built from source, for the
            disk-backed fits of study 16; needs autoconf, automake, libtool,
            make, g++ and the libnuma headers

Needs Linux on x86-64 with git, curl, bzip2 and python3 with pip.
Afterwards: source software/env.sh
TEXT
}
case "${1:-}" in -h|--help) usage; exit 0;; esac
parts=("$@")
[[ ${#parts[@]} -gt 0 ]] || parts=(analysis cpu gpu meep openems)
for part in "${parts[@]}"; do
    case "$part" in analysis|cpu|gpu|meep|openems|memtier) ;; *) usage >&2; exit 2;; esac
done
root=$(cd "$(dirname "$0")/.." && pwd)
soft="$root/software"
envs="$soft/env"
mkdir -p "$envs"
for tool in git curl bzip2 python3; do
    command -v "$tool" > /dev/null || { echo "setup.sh: $tool is missing" >&2; exit 1; }
done
export UV_CACHE_DIR="$envs/cache/uv" UV_PYTHON_INSTALL_DIR="$envs/python" UV_PYTHON_DOWNLOADS=manual
uv=$(command -v uv || true)
if [[ -z "$uv" ]]; then
    uv="$envs/uv/bin/uv"
    [[ -x "$uv" ]] || python3 -m pip install --quiet --target "$envs/uv" uv==0.12.19
fi
python311() {
    "$uv" python install 3.11.16 --no-bin
    "$uv" python find --managed-python 3.11.16
}
venv() {
    [[ -x "$envs/$1/bin/python" ]] || "$uv" venv --python "$(python311)" "$envs/$1"
    "$uv" pip install --python "$envs/$1/bin/python" -r "$root/environments/$2"
}
checkouts() {
    local first="" name sha target
    while read -r name sha; do
        target="$soft/rfx-$name"
        if [[ ! -d "$target/.git" ]]; then
            if [[ -z "$first" ]]; then
                git clone --quiet --no-checkout https://github.com/bk-squared/rfx "$target"
            else
                git clone --quiet --no-checkout "$first" "$target"
            fi
            git -C "$target" checkout --quiet --detach "$sha"
        fi
        [[ $(git -C "$target" rev-parse HEAD) == "$sha" ]]
        [[ -n "$first" ]] || first="$target"
    done < "$root/environments/rfx-revisions.tsv"
}
lines=()
for part in "${parts[@]}"; do
    case "$part" in
        analysis)
            venv analysis plotting.txt
            lines+=("export ANALYSIS_PYTHON=\"$envs/analysis/bin/python\"")
            ;;
        cpu)
            checkouts
            venv cpu rfx-cpu.txt
            for name in BOXES CAVITY DESIGN PATCH EXTRAPOLATION IDENTIFICATION; do
                lines+=("export ${name}_PYTHON=\"$envs/cpu/bin/python\"")
            done
            ;;
        gpu)
            checkouts
            venv gpu rfx-gpu.txt
            JAX_PLATFORMS=cuda,cpu "$envs/gpu/bin/python" -c 'import jax; print("JAX", jax.__version__, jax.devices())'
            for name in CAVITY DESIGN PATCH; do
                lines+=("export ${name}_GPU_PYTHON=\"$envs/gpu/bin/python\"")
            done
            ;;
        meep)
            checkouts
            if [[ ! -x "$envs/bin/micromamba" ]]; then
                curl -fsSL --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/latest -o "$envs/micromamba.tar.bz2"
                tar --no-same-owner -xjf "$envs/micromamba.tar.bz2" -C "$envs" bin/micromamba
            fi
            [[ -x "$envs/meep/bin/python" ]] || MAMBA_ROOT_PREFIX="$envs/mamba" "$envs/bin/micromamba" create -y -p "$envs/meep" --strict-channel-priority -f "$root/environments/meep.yml"
            "$envs/meep/bin/python" -c 'import meep, numpy, scipy; print("Meep", meep.__version__, "NumPy", numpy.__version__, "SciPy", scipy.__version__)'
            lines+=("export MEEP_PYTHON=\"$envs/meep/bin/python\"")
            ;;
        openems)
            checkouts
            if [[ ! -d "$soft/openEMS/.git" ]]; then
                git clone --quiet --no-checkout https://github.com/thliebig/openEMS "$soft/openEMS"
                git -C "$soft/openEMS" checkout --quiet --detach 2000574e8785667a4ad107ad32a304a5034d872a
            fi
            [[ $(git -C "$soft/openEMS" rev-parse HEAD) == 2000574e8785667a4ad107ad32a304a5034d872a ]]
            native=${OPENEMS_PYTHON:-$(command -v python || command -v python3)}
            "$native" -c 'import openEMS, CSXCAD, numpy, scipy, matplotlib; print("openEMS", openEMS.__version__, "CSXCAD", CSXCAD.__version__)' || {
                echo "setup.sh: $native does not import openEMS and CSXCAD; install them (environments/openems.md) or set OPENEMS_PYTHON" >&2
                exit 1
            }
            lines+=("export OPENEMS_PYTHON=\"$native\"")
            ;;
        memtier)
            if [[ ! -f "$envs/memkind/lib/libmemtier.so" ]]; then
                [[ -d "$envs/memkind-src/.git" ]] || git clone --quiet --depth 1 --branch v1.14.0 https://github.com/memkind/memkind "$envs/memkind-src"
                (cd "$envs/memkind-src" && ./autogen.sh && ./configure --prefix="$envs/memkind" && make -j"$(nproc)" && make install)
            fi
            [[ -f "$envs/memkind/lib/libmemtier.so" ]]
            lines+=("export N3_MEMTIER=\"$envs/memkind/lib/libmemtier.so\"")
            ;;
    esac
done
touch "$soft/env.sh"
for line in "${lines[@]}"; do
    key=${line%%=*}
    grep -v "^$key=" "$soft/env.sh" > "$soft/env.sh.new" || true
    printf '%s\n' "$line" >> "$soft/env.sh.new"
    mv "$soft/env.sh.new" "$soft/env.sh"
done
echo "setup.sh: wrote $soft/env.sh"
