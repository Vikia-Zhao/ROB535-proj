"""Download the pinned official checkpoint without importing or loading torch.

Run: uv run --extra gpu python scripts/download_model.py
"""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from pred_safety_autdrive.code_as_world import MODEL_ID, MODEL_REVISION

root = Path("checkpoints/code-as-world-4b")
snapshot_download(
    MODEL_ID,
    revision=MODEL_REVISION,
    local_dir=root,
    allow_patterns=["*.json", "*.jinja", "*.safetensors"],
)
(root / "provenance.json").write_text(
    json.dumps({"model_id": MODEL_ID, "revision": MODEL_REVISION}, indent=2)
)
print(root.resolve())
