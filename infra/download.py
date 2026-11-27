"""Stage the pinned checkpoint and drafter into the arm's Modal volume."""

import modal

CHECKPOINT_REPO = "meta-models/Muse-Glimmer-30B"
CHECKPOINT_REVISION = "cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER_REPO = "meta-models/Muse-Glimmer-30B-assistant"
DRAFTER_REVISION = "c676cce91658f9568aaf264a416211e2782735b7"
WEIGHTS_ROOT = "/weights"

volume = modal.Volume.from_name("muse-weights", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface-hub==1.33.0", "hf-xet==1.8.0", "tqdm==4.70.1"
)
app = modal.App("muse-download", image=image)


@app.function(volumes={WEIGHTS_ROOT: volume}, timeout=3600, cpu=8.0, memory=32768)
def fetch(repo: str, revision: str):
    import os
    import time

    from huggingface_hub import snapshot_download

    target = os.path.join(WEIGHTS_ROOT, revision)
    os.makedirs(target, exist_ok=True)
    start = time.time()
    snapshot_download(repo_id=repo, revision=revision, local_dir=target, max_workers=16)
    volume.commit()
    listing = []
    for root, _dirs, files in os.walk(target):
        for name in files:
            path = os.path.join(root, name)
            listing.append((os.path.relpath(path, target), os.path.getsize(path)))
    return {
        "repo": repo,
        "revision": revision,
        "seconds": round(time.time() - start, 1),
        "bytes": sum(size for _name, size in listing),
        "files": sorted(listing),
    }


@app.local_entrypoint()
def main():
    jobs = [(CHECKPOINT_REPO, CHECKPOINT_REVISION), (DRAFTER_REPO, DRAFTER_REVISION)]
    for result in fetch.starmap(jobs):
        print(f"{result['repo']}  {result['bytes'] / 2**30:.2f} GiB in {result['seconds']}s")
        for name, size in result["files"]:
            print(f"    {size:>14,}  {name}")
