import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, snapshot_download

print("HfApi endpoint:", HfApi().endpoint, flush=True)
target = os.environ.get("TOOLFORGE_BASE_MODEL", "./models/Qwen3-4B")
path = snapshot_download(
    repo_id="Qwen/Qwen3-4B",
    local_dir=target,
    max_workers=4,
)
print("DONE:", path, flush=True)
