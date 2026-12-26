#!/bin/sh
set -eu
root=${1:?Usage: stage_runtime.sh EXPERIMENT_DIRECTORY}
mkdir -p "$root"
image='harbor.sourcefind.cn:5443/hcu/admin/base/custom@sha256:e4028da0b18fdd16f07724eb8146699029f47ef5799433d178fada08e3151ad0'
socket="$root/containerd.sock"
if ! ctr --address "$socket" version >/dev/null 2>&1; then
    cat > "$root/containerd.toml" <<'EOF'
version = 3
disabled_plugins = ["io.containerd.cri.v1.runtime", "io.containerd.cri.v1.images", "io.containerd.grpc.v1.cri"]
EOF
    nohup containerd --config "$root/containerd.toml" --root "$root/ctr-root" \
        --state "$root/ctr-state" --address "$socket" >> "$root/containerd.log" 2>&1 </dev/null &
    echo "$!" > "$root/containerd.pid"
    for n in 1 2 3 4 5 6 7 8 9 10; do
        if ctr --address "$socket" version >/dev/null 2>&1; then break; fi
        sleep 1
    done
fi
ctr --address "$socket" version >/dev/null
if [ -s "$root/image.ready" ]; then exit 0; fi
if [ -s "$root/image-pull.pid" ] && kill -0 "$(cat "$root/image-pull.pid")" 2>/dev/null; then exit 0; fi
nohup sh -c '
  set -eu
  ctr --address "$1" --namespace hadmc3 images pull --local --platform linux/amd64 --max-concurrent-downloads 2 "$2"
  printf "%s\\n" "$2" > "$3/image.ready"
' sh "$socket" "$image" "$root" >> "$root/image-pull.log" 2>&1 </dev/null &
echo "$!" > "$root/image-pull.pid"
