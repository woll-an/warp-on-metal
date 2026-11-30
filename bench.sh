#!/bin/zsh
# The README's results: the tests, CPU against Metal from the same targets, and the samples per second.
cd "$(dirname "$0")"
gpu_idle() {  # waits until the GPU has been under 10% busy for 30 s (the backend declines a busy GPU)
  local idle=0
  while [ $idle -lt 30 ]; do
    u=$(ioreg -r -d 1 -w 0 -c IOAccelerator | grep -oE '"Device Utilization %"=[0-9]+' | head -1 | grep -oE '[0-9]+$')
    if [ "${u:-0}" -lt 10 ]; then idle=$((idle + 2)); else idle=0; fi
    sleep 2
  done
}
sysctl -n machdep.cpu.brand_string
echo "== tests"; gpu_idle; uv run pytest -q 2>&1 | tail -1
echo "== CPU against Metal"
uv run examples/robots.py --device cpu --worlds 64 --samples 50 --warmup 0 --save /tmp/go2_cpu.npz
gpu_idle; uv run examples/robots.py --device metal --worlds 64 --samples 50 --warmup 0 --save /tmp/go2_metal.npz
uv run examples/compare.py /tmp/go2_cpu.npz /tmp/go2_metal.npz
echo "== samples per second"
for n in 64 256 1024 4096; do gpu_idle; uv run examples/robots.py --device metal --worlds $n; done
for n in 64 256 1024; do uv run examples/robots.py --device cpu --worlds $n; done
