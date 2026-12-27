# Shared by the three launchers. Each run starts with a clean source tree.
set -euo pipefail
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
results=${FACD_RESULTS:-"$source_dir/../results"}
mkdir -p "$results"
results=$(cd "$results" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONOPTIMIZE
stage() {
    target="$results/$1"
    scratch=$(mktemp -d "$results/.run-XXXXXXXX")
    export MPLCONFIGDIR="$scratch/mpl"
    trap 'echo "Incomplete run retained in $scratch" >&2' EXIT
    cp -R "$source_dir" "$scratch/facd_sim"
    cd "$scratch/facd_sim"
    echo "Working in $PWD"
}
publish() {
    python publish.py "$source_dir" "$target" "$@"
    trap - EXIT
    cd "$source_dir"
    python -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$scratch"
    echo "Saved $target"
}
