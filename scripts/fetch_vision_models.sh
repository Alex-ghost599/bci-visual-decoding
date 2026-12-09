#!/usr/bin/env bash
# Fetch the public vision models used as SESAME targets (safetensors + configs only) from hf-mirror, direct
# connection, no token. Resumable, single instance, <= 3 parallel transfers, sha256 checked against the LFS oid.
#   setsid nohup bash scripts/fetch_vision_models.sh >> /workspace/data/bci/pretrained/hf/fetch.log 2>&1 &
set -uo pipefail
DEST=${DEST:-/workspace/data/bci/pretrained/hf}
mkdir -p "$DEST"
exec 9>"$DEST/.fetch.lock"
flock -n 9 || { echo "fetch already running"; exit 0; }
python3 - "$DEST" <<'PY' > "$DEST/manifest.tsv"
import json, sys, time, urllib.request
dest = sys.argv[1]
want = {
    "OpenGVLab/InternViT-6B-448px-V1-5": lambda p: p.endswith((".safetensors", ".json", ".py")),
    "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k": lambda p: p in ("open_clip_model.safetensors", "open_clip_config.json"),
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": lambda p: p in ("open_clip_model.safetensors", "open_clip_config.json"),
    "facebook/dinov2-giant": lambda p: p in ("model.safetensors", "config.json", "preprocessor_config.json"),
}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for repo, keep in want.items():
    for attempt in range(5):
        try:
            tree = json.load(opener.open(f"https://hf-mirror.com/api/models/{repo}/tree/main", timeout=60)); break
        except Exception:
            time.sleep(10)
    for f in tree:
        if f.get("type") == "file" and keep(f["path"]):
            oid = (f.get("lfs") or {}).get("oid", "-")
            print(f"{repo}\t{f['path']}\t{f['size']}\t{oid}")
PY
echo "$(date -u +%FT%TZ) manifest: $(wc -l < "$DEST/manifest.tsv") files"
fetch_one() {
  local repo=$1 path=$2 size=$3 oid=$4 dest=$5
  local out="$dest/$repo/$path"
  mkdir -p "$(dirname "$out")"
  [ -f "$out.ok" ] && return 0
  for try in 1 2 3 4 5; do
    curl --noproxy '*' -sS -L -C - --retry 3 -m 7200 -o "$out" "https://hf-mirror.com/$repo/resolve/main/$path" && \
      [ "$(stat -c %s "$out")" = "$size" ] && break
    sleep 20
  done
  if [ "$oid" != "-" ]; then
    [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$oid" ] || { echo "sha256 mismatch: $out"; rm -f "$out"; return 1; }
  fi
  touch "$out.ok"; echo "$(date -u +%FT%TZ) ok $repo/$path"
}
export -f fetch_one
awk -F'\t' -v d="$DEST" '{print $1, $2, $3, $4, d}' "$DEST/manifest.tsv" | xargs -P 3 -n 5 bash -c 'fetch_one "$@"' _ 9>&-
echo "$(date -u +%FT%TZ) done: $(find "$DEST" -name '*.ok' | wc -l) of $(wc -l < "$DEST/manifest.tsv") files verified"
