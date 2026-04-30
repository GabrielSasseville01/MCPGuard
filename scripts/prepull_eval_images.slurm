#!/bin/bash
#SBATCH --job-name=convert-img-tarballs
#SBATCH --account=aip-plbacon
#SBATCH --output=logs/convert-img-tarballs-%j.out
#SBATCH --error=logs/convert-img-tarballs-%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1

# Converts the existing podman overlay image store on $SCRATCH to per-image
# tarballs in $SCRATCH/swebench-image-tarballs/. This dramatically reduces
# Lustre inode usage: from ~5M files (overlay layers) to ~500 files (tarballs).
#
# Strategy: for each image, save to $SLURM_TMPDIR (node-local NVMe),
# remove the image from the overlay store (frees thousands of inodes on scratch),
# then move the tarball to $SCRATCH. Net: -thousands of inodes + 1 per image.
#
# Usage: sbatch scripts/convert_overlay_to_tarballs.slurm

set -e
cd /scratch/g/gabsass/mcp-adversary-rlvf

echo "Convert overlay image store to tarballs"
echo "Node: $SLURM_NODELIST  Job: $SLURM_JOB_ID"

module load StdEnv/2023 podman/5.7.1 2>/dev/null || module load podman/5.7.1 2>/dev/null || module load podman
module load httpproxy/1.0

OVERLAY_STORE="$SCRATCH/podman-image-store"
TARBALLS_DIR="$SCRATCH/swebench-image-tarballs"
LOCAL_SAVE="$SLURM_TMPDIR/podman-save"
LOCAL_RUNROOT="/tmp/$USER/podman-prepull-run"

mkdir -p "$LOCAL_SAVE" "$LOCAL_RUNROOT" "$HOME/.config/containers"

cat > "$HOME/.config/containers/containers.conf" << 'CONEOF'
[engine]
cgroup_manager = "cgroupfs"
events_logger = "file"
[network]
network_backend = "netavark"
CONEOF

# Write a storage.conf pointing explicitly at the overlay store we want to use.
# This overrides any stale storage.conf that might point to a wrong graphRoot.
STORAGE_CONF_TMP="$SLURM_TMPDIR/storage.conf"
cat > "$STORAGE_CONF_TMP" << STOEOF
[storage]
driver = "overlay"
graphRoot = "$OVERLAY_STORE"
runRoot = "$LOCAL_RUNROOT"

[storage.options.overlay]
ignore_chown_errors = "true"
STOEOF

export CONTAINERS_CONF="$HOME/.config/containers/containers.conf"
export CONTAINERS_STORAGE_CONF="$STORAGE_CONF_TMP"
export XDG_RUNTIME_DIR="/tmp/$USER/podman-convert-runtime"
mkdir -p "$XDG_RUNTIME_DIR"

# Use the scratch overlay store as primary so we can rm from it
ARGS=(--root="$OVERLAY_STORE" --runroot="$LOCAL_RUNROOT"
      --storage-driver=overlay
      --storage-opt=overlay.ignore_chown_errors=true)

echo "Listing images in overlay store..."
IMGS=$(podman "${ARGS[@]}" images --format "{{.Repository}}:{{.Tag}}" 2>&1 | grep -v '<none>:' | grep -v '^level=' | grep -v '^time=' || true)
N=$(echo "$IMGS" | grep -c . || true)
echo "Found $N images in overlay store"

if [ "$N" -eq 0 ]; then
    echo "No images found — check overlay store manually:"
    podman "${ARGS[@]}" images 2>&1 | head -20 || true
    echo "images.json count: $(python3 -c 'import json; print(len(json.load(open(\"$OVERLAY_STORE/overlay-images/images.json\"))))' 2>/dev/null || echo '?')"
    exit 1
fi

S=0; F=0; SK=0

# Process the first image specially: we need to free inodes before we can
# create the tarballs directory on scratch.
FIRST_IMG=$(echo "$IMGS" | head -1)
FIRST_TAR="$LOCAL_SAVE/first_image.tar"

echo "[FIRST] Saving $FIRST_IMG to local tmp..."
if podman "${ARGS[@]}" save -o "$FIRST_TAR" "$FIRST_IMG" 2>&1; then
    echo "[FIRST] Removing $FIRST_IMG from overlay store (frees inodes)..."
    podman "${ARGS[@]}" image rm -f "$FIRST_IMG" 2>&1 || true
    # Now create the tarballs dir and move the first tarball
    mkdir -p "$TARBALLS_DIR"
    FNAME="${FIRST_IMG//[:\/]/_}.tar"
    mv "$FIRST_TAR" "$TARBALLS_DIR/$FNAME"
    echo "[OK] $FIRST_IMG → $FNAME"
    S=$((S+1))
else
    echo "[FAIL] Could not save $FIRST_IMG"
    F=$((F+1))
fi

# Process remaining images
while IFS= read -r img; do
    [ -z "$img" ] && continue
    [ "$img" = "$FIRST_IMG" ] && continue

    tar_name="${img//[:\/]/_}.tar"
    tar_dest="$TARBALLS_DIR/$tar_name"

    if [ -f "$tar_dest" ]; then
        SK=$((SK+1)); continue
    fi

    local_tar="$LOCAL_SAVE/current.tar"
    echo "[SAVE] $img"
    if podman "${ARGS[@]}" save -o "$local_tar" "$img" 2>&1; then
        podman "${ARGS[@]}" image rm -f "$img" 2>&1 || true
        mv "$local_tar" "$tar_dest"
        echo "[OK]   $img"
        S=$((S+1))
    else
        echo "[FAIL] $img"
        F=$((F+1))
    fi
done <<< "$(echo "$IMGS" | tail -n +2)"

echo ""
echo "Done: $S converted, $SK skipped, $F failed"
echo "Tarballs in $TARBALLS_DIR: $(ls "$TARBALLS_DIR" 2>/dev/null | wc -l)"
du -sh "$TARBALLS_DIR" 2>/dev/null || true

# Delete the overlay store to recover all those Lustre inodes.
# Eval jobs will load images from the tarballs created above.
if [ $F -eq 0 ] || [ $S -gt 0 ]; then
    echo ""
    echo "Deleting overlay store to recover inodes..."
    rm -rf "$OVERLAY_STORE" && echo "Overlay store deleted." || echo "WARNING: rm -rf failed"
    lfs quota -h -u "$USER" /scratch 2>/dev/null | head -5 || true
else
    echo "WARNING: no images converted — keeping overlay store intact."
fi
