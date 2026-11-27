import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.15.0", "cuda-toolkit==13.2.2", "ninja==1.13.2")
app = modal.App("muse-probe", image=image)


@app.function(timeout=600)
def find_nvcc():
    import glob
    import os
    import subprocess

    out = {}
    out["which"] = subprocess.run(["which", "nvcc"], capture_output=True, text=True).stdout
    hits = glob.glob("/usr/local/**/bin/nvcc", recursive=True)
    hits += glob.glob("/usr/local/lib/python3.12/site-packages/nvidia/**/nvcc", recursive=True)
    hits += glob.glob("/usr/local/lib/python3.12/site-packages/**/bin/nvcc", recursive=True)
    out["glob"] = sorted(set(hits))
    root = "/usr/local/lib/python3.12/site-packages/nvidia"
    out["nvidia_dirs"] = sorted(os.listdir(root)) if os.path.isdir(root) else None
    for probe in ("cuda_nvcc", "cuda_runtime", "cuda_cccl"):
        path = os.path.join(root, probe)
        if os.path.isdir(path):
            out[probe] = sorted(os.listdir(path))
    try:
        import cuda.pathfinder as pf

        out["pathfinder"] = sorted(a for a in dir(pf) if not a.startswith("_"))
    except Exception as exc:
        out["pathfinder"] = str(exc)
    out["cuda_toolkit_files"] = sorted(glob.glob("/usr/local/lib/python3.12/site-packages/cuda*"))
    return out


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(find_nvcc.remote(), indent=2))
