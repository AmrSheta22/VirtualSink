"""Network-only recovery fetch of the public pinned checkpoint, never training."""
import argparse
import hashlib
from pathlib import Path
import time
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    a = p.parse_args()
    path = a.root/'model-http-download'
    if path.exists(): raise RuntimeError('preserve existing download; choose a new recovery path')
    url = ('https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/'
           '060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors')
    digest = hashlib.sha256(); count = 0; began = time.monotonic()
    # A unique query bypasses a cached byte-range diagnostic response.
    with urllib.request.urlopen(url+'?download=true', timeout=60) as response, path.open('xb') as out:
        while True:
            block = response.read(8*1024*1024)
            if not block: break
            out.write(block); digest.update(block); count += len(block)
            if count%(128*1024*1024)==0: print('HTTP_PROGRESS', count, time.monotonic()-began, flush=True)
    if count != 988097824 or digest.hexdigest() != a.sha256:
        raise ValueError('checkpoint size/hash failed; partial evidence preserved')
    print('HTTP_VERIFIED', count, digest.hexdigest(), time.monotonic()-began, flush=True)


if __name__ == '__main__': main()
