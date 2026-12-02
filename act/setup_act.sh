#!/usr/bin/env bash
# The ACT baseline's venv on the Thor host: ~/act-venv (Python 3.12), separate from GR00T's and
# out of the ROS image. Torch is GR00T's build (2.13.0 / torchvision 0.28.0, cu132 aarch64, from
# the same index as Isaac-GR00T/scripts/deployment/thor/pyproject.toml), pinned so that LeRobot's
# own requirement (torch <2.16) cannot pull a PyPI build without Thor's CUDA.
#
#   act/setup_act.sh          (then: source ~/act-venv/bin/activate)
set -euo pipefail
VENV=~/act-venv
TORCH_INDEX=https://download.pytorch.org/whl/cu132

[ -x "$VENV/bin/python" ] || uv venv --python /usr/bin/python3.12 "$VENV"   # re-runs keep it
source "$VENV/bin/activate"
uv pip install --index-url "$TORCH_INDEX" "torch==2.13.0+cu132" "torchvision==0.28.0+cu132"
printf 'torch==2.13.0+cu132\ntorchvision==0.28.0+cu132\n' > "$VENV/constraints.txt"
# PyPI only from here: the torch index also carries old copies of common packages (requests 2.28),
# which uv would take from it first. Torch is installed and pinned already.
uv pip install --constraint "$VENV/constraints.txt" \
  "lerobot==0.7.0" pyzmq msgpack msgpack-numpy pyarrow
python - <<'EOF'
import torch, lerobot
from lerobot.policies.act.modeling_act import ACTPolicy
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("OK: torch", torch.__version__, "| lerobot", lerobot.__version__, "|", torch.cuda.get_device_name(0), (x @ x).float().abs().mean().item() > 0)
EOF
