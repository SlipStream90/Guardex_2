"""Prove the no-pretrained-model rule mechanically, rather than asserting it.

Fails loudly if produce/ ever grows an import of a deep-learning runtime, or if
a weights file appears anywhere near it. Cheap to run in CI.
"""
from __future__ import annotations
import ast, os, sys

BANNED_MODULES = {
    "torch", "torchvision", "tensorflow", "keras", "onnx", "onnxruntime",
    "ultralytics", "mmdet", "mmcv", "detectron2", "timm", "transformers",
    "open_clip", "clip", "segment_anything", "huggingface_hub", "paddle",
    "paddleocr", "caffe", "mxnet", "jax", "flax", "tflite_runtime",
}
BANNED_SUFFIXES = (".pt", ".pth", ".onnx", ".pb", ".tflite", ".caffemodel",
                   ".weights", ".h5", ".safetensors", ".bin", ".params")
# OpenCV ships learned detectors too; using one would break the rule just as
# surely as importing torch would.
BANNED_CV2_CALLS = {
    "dnn", "readNet", "readNetFromONNX", "readNetFromCaffe",
    "readNetFromTensorflow", "readNetFromDarknet", "CascadeClassifier",
    "HOGDescriptor_getDefaultPeopleDetector", "FaceDetectorYN_create",
    "FaceRecognizerSF_create", "wechat_qrcode",
}


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg = os.path.join(root, "produce")
    bad: list[str] = []
    imported: set[str] = set()

    for dirpath, _, names in os.walk(pkg):
        for n in names:
            path = os.path.join(dirpath, n)
            rel = os.path.relpath(path, root)
            if n.lower().endswith(BANNED_SUFFIXES):
                bad.append(f"weights-like file present: {rel}")
            if not n.endswith(".py"):
                continue
            tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    mods = [node.module or ""]
                elif isinstance(node, ast.Attribute):
                    if (isinstance(node.value, ast.Name) and node.value.id == "cv2"
                            and node.attr in BANNED_CV2_CALLS):
                        bad.append(f"{rel}: uses a learned OpenCV model "
                                   f"(cv2.{node.attr})")
                    continue
                else:
                    continue
                for m in mods:
                    top = m.split(".")[0]
                    imported.add(top)
                    if top in BANNED_MODULES:
                        bad.append(f"{rel}: imports {m}")

    local = {os.path.splitext(n)[0] for n in os.listdir(pkg) if n.endswith(".py")}
    third_party = sorted(imported - set(sys.stdlib_module_names) - local
                         - {"produce", ""})
    print("produce/ third-party imports:", ", ".join(third_party) or "(none)")
    if bad:
        print("\nFAIL - the no-pretrained-model rule is broken:")
        for b in sorted(set(bad)):
            print("  -", b)
        return 1
    print("no deep-learning runtime imported, no learned OpenCV model used, "
          "no weights file present")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
