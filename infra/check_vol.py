import modal

volume = modal.Volume.from_name("muse-weights", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12")
app = modal.App("muse-volcheck", image=image)


@app.function(volumes={"/weights": volume}, timeout=600)
def listing():
    import os

    out = []
    for root, _dirs, files in os.walk("/weights"):
        for name in files:
            path = os.path.join(root, name)
            out.append((os.path.relpath(path, "/weights"), os.path.getsize(path)))
    return sorted(out)


@app.local_entrypoint()
def main():
    rows = listing.remote()
    total = 0
    for name, size in rows:
        total += size
        print(f"{size:>14,}  {name}")
    print(f"TOTAL {total/2**30:.2f} GiB in {len(rows)} files")
