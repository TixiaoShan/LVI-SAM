#!/bin/bash
# Download one of the paper's datasets from the authors' Google Drive folder
# (https://drive.google.com/drive/folders/1q2NZnsgNmezFemoxhHnrDnp1JV_bqrgV) into <data_dir>/<name>.bag.
#   docker/fetch_dataset.sh <data_dir> [handheld|jackal|garden]   (handheld: 10.3 GB, jackal: 25.1 GB, garden: 13.1 GB)
# Google Drive often answers a plain download of these large files with "Quota exceeded",
# while HTTP range requests still work, so the file is fetched in 256 MB ranges (2 in parallel)
# and concatenated; a range refused with "Quota exceeded" is retried every FETCH_RETRY_WAIT seconds
# (default 300, up to 60 times). Parts already downloaded are kept, so the script can be rerun.
# Needs curl and xargs on the host.
set -euo pipefail
DIR=${1:?usage: fetch_dataset.sh <data_dir> [handheld|jackal|garden]}
NAME=${2:-handheld}
case "$NAME" in
    handheld) ID=1lE32SwMqvLpAI39zIlGe1QzLqS3d0CTA; SIZE=10270073787 ;;
    jackal)   ID=1Woiq_WXJ_BLfugQdI4m5z_KX7rIga1mS; SIZE=25149728848 ;;
    garden)   ID=1GgkBF0Nql8yMR-edQ7rWhU1MNXM6iKwc; SIZE=13149656531 ;;
    *) echo "unknown dataset: $NAME" >&2; exit 2 ;;
esac
URL="https://drive.usercontent.google.com/download?id=${ID}&export=download&confirm=t"
CHUNK=$((256 * 1024 * 1024))
mkdir -p "$DIR/${NAME}.parts"
cd "$DIR"
if [ -f "${NAME}.bag" ]; then ls -l "${NAME}.bag"; exit 0; fi

N=$(( (SIZE + CHUNK - 1) / CHUNK ))
echo "[fetch] $NAME.bag: $SIZE bytes in $N parts"

fetch_part() {
    i=$1
    start=$((i * CHUNK)); end=$((start + CHUNK - 1)); [ "$end" -lt "$SIZE" ] || end=$((SIZE - 1))
    want=$((end - start + 1))
    f="${NAME}.parts/$(printf '%05d' "$i")"
    for _ in $(seq 60); do
        if [ -f "$f" ] && [ "$(stat -c %s "$f")" -eq "$want" ]; then return 0; fi
        curl -sL --max-time 1800 -r "${start}-${end}" -o "$f" "$URL" || true
        if [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -ne "$want" ]; then
            # usually Drive's "Quota exceeded" page: wait and retry
            sleep "${FETCH_RETRY_WAIT:-300}"
        fi
    done
    echo "[fetch] part $i failed" >&2; return 1
}
export -f fetch_part
export NAME URL CHUNK SIZE
seq 0 $((N - 1)) | xargs -P 2 -I{} bash -c 'fetch_part {}'
cat "${NAME}.parts"/* > "${NAME}.bag.tmp"
[ "$(stat -c %s "${NAME}.bag.tmp")" -eq "$SIZE" ] || { echo "[fetch] size mismatch" >&2; exit 1; }
mv "${NAME}.bag.tmp" "${NAME}.bag"
rm -rf "${NAME}.parts"
ls -l "${NAME}.bag"
