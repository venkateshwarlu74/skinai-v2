"""Download ONNX Runtime Web 1.20.1 into app/vendor/ort so the app runs fully offline.

Without these files the app loads ONNX Runtime Web from the jsDelivr CDN instead
(index.html tries the local copy first). Standard library only:

    python get_ort_offline.py
"""
import os
import urllib.request

VERSION = "1.20.1"
BASE = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{VERSION}/dist/"
FILES = ["ort.min.js",
         "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
         "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"]


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "ort")
    os.makedirs(out, exist_ok=True)
    for f in FILES:
        dst = os.path.join(out, f)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print("have", f)
            continue
        print("get ", f)
        urllib.request.urlretrieve(BASE + f, dst + ".part")
        os.replace(dst + ".part", dst)
    print("ONNX Runtime Web", VERSION, "ready in", out)


if __name__ == "__main__":
    main()
