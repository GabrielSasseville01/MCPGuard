#!/bin/bash
#SBATCH --job-name=warm-images
#SBATCH --account=mila
#SBATCH --output=logs/warm-images-%j.out
#SBATCH --error=logs/warm-images-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=main
#SBATCH --nodes=1

# Warm image cache: pull SWE-bench Docker images and save each as a single OCI
# tar archive on $SCRATCH/image-tars/.  Each .tar is one inode, which avoids the
# BeeGFS inode quota that is hit when images are unpacked directly into $SCRATCH.
#
# The training job (run_swesmith_grpo_1gpu.slurm) uses 'podman load' to bring
# the tars into $SLURM_TMPDIR/podman-storage at startup — no network pull needed.
#
# Usage:
#   sbatch scripts/warm_images.slurm
#   # Wait for completion, then submit training:
#   sbatch scripts/run_swesmith_grpo_1gpu.slurm

set -e

export IMAGE_TARS_DIR="$SCRATCH/image-tars"
mkdir -p "$IMAGE_TARS_DIR" logs

# ── Load .env ─────────────────────────────────────────────────────────────────
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# ── bin/podman wrapper in PATH ────────────────────────────────────────────────
# The wrapper auto-loads the podman module and sets --root=$SLURM_TMPDIR/podman-storage
export PATH="$(pwd)/bin:$PATH"
export XDG_RUNTIME_DIR="/tmp/$USER/podman-runtime"
export CONTAINERS_STORAGE_CONF="$HOME/.config/containers/storage.conf"
mkdir -p "$XDG_RUNTIME_DIR"

# Write storage.conf pointing at SLURM_TMPDIR (no additionalimagestores needed here)
mkdir -p "$HOME/.config/containers"
cat > "$HOME/.config/containers/storage.conf" << EOF
[storage]
driver = "overlay"
graphroot = "${SLURM_TMPDIR}/podman-storage"
runroot = "/tmp/${USER}/containers"

[storage.options.overlay]
ignore_chown_errors = "true"
mount_program = ""
EOF

# ── Activate virtualenv for pyarrow ──────────────────────────────────────────
source .venv/bin/activate

echo "Reading validation.parquet to enumerate images..."
IMAGES_FILE="$SLURM_TMPDIR/images_to_warm.txt"

python3 - << PYEOF
import os, sys
try:
    import pyarrow.parquet as pq
except ImportError:
    print("pyarrow not available; install it or activate venv", file=sys.stderr)
    sys.exit(1)

scratch = os.environ['SCRATCH']
val_parquet = os.path.join(scratch, 'swesmith', 'validation.parquet')
image_tars_dir = os.environ['IMAGE_TARS_DIR']
output_file = os.path.join(os.environ['SLURM_TMPDIR'], 'images_to_warm.txt')

if not os.path.exists(val_parquet):
    print(f"ERROR: {val_parquet} not found", file=sys.stderr); sys.exit(1)

table = pq.read_table(val_parquet)
iids = table.column('instance_id').to_pylist()
imgs = table.column('image_name').to_pylist() if 'image_name' in table.column_names else [None]*len(iids)

def image_name(iid, img):
    if img:
        s = str(img)
        return s if s.startswith(('docker.io/','quay.io/','ghcr.io/')) else f"docker.io/{s}"
    return f"docker.io/swebench/sweb.eval.x86_64.{iid.replace('__','_1776_')}:latest".lower()

def tar_name(img):
    return img.replace('/', '_').replace(':', '_') + '.tar'

unique = sorted(set(image_name(i, m) for i, m in zip(iids, imgs)))
print(f"Total unique validation images: {len(unique)}")

to_warm = [(img, tar_name(img)) for img in unique
           if not os.path.exists(os.path.join(image_tars_dir, tar_name(img)))]
print(f"Already cached: {len(unique) - len(to_warm)}  |  Need to pull: {len(to_warm)}")

with open(output_file, 'w') as f:
    for img, tar in to_warm:
        f.write(f"{img}\t{tar}\n")
print(f"List written to {output_file}")
PYEOF

# ── Pull each image → save as tar → remove from local storage ─────────────────
PULLED=0; FAILED=0; SKIPPED=0
while IFS=$'\t' read -r IMG_NAME TAR_NAME; do
    TAR_PATH="$IMAGE_TARS_DIR/$TAR_NAME"
    if [ -f "$TAR_PATH" ]; then
        echo "  ✅ Already exists: $TAR_NAME"; SKIPPED=$((SKIPPED+1)); continue
    fi
    echo ""
    echo "  ⬇  Pulling: $IMG_NAME"
    if podman pull "$IMG_NAME"; then
        echo "  💾 Saving → $TAR_PATH"
        if podman save --format docker-archive -o "$TAR_PATH" "$IMG_NAME"; then
            echo "  ✅ Saved: $TAR_NAME ($(du -sh "$TAR_PATH" | cut -f1))"
            PULLED=$((PULLED+1))
            # Free local storage so the next image can be pulled without running out
            podman rmi "$IMG_NAME" 2>/dev/null || true
        else
            echo "  ❌ Save failed for $TAR_NAME"; rm -f "$TAR_PATH"; FAILED=$((FAILED+1))
        fi
    else
        echo "  ❌ Pull failed for $IMG_NAME"; FAILED=$((FAILED+1))
    fi
done < "$IMAGES_FILE"

echo ""
echo "============================================"
echo "Image warming complete:"
echo "  Pulled & saved : $PULLED"
echo "  Skipped (exist): $SKIPPED"
echo "  Failed         : $FAILED"
echo "  Tars dir       : $IMAGE_TARS_DIR"
ls -lh "$IMAGE_TARS_DIR" | tail -20
echo "============================================"

