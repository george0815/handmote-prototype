#!/usr/bin/env bash
# Convert the MediaPipe hand-tracking models to ONNX for the Dolphin fork's
# in-process HandTracking backend (ONNX Runtime).
#
# Source: models/hand_landmarker.task (auto-downloaded by the prototype on
# first run). The .task is a zip of two all-builtin-op tflite models:
#   hand_detector.tflite          [1,192,192,3] -> [1,2016,18] boxes, [1,2016,1] scores
#   hand_landmarks_detector.tflite [1,224,224,3] -> [1,63] landmarks (+ score,
#                                                    presence, world landmarks)
#
# Both convert cleanly with tf2onnx (NHWC preserved). Verified 2026-07-05:
# ONNX matches tflite to < 2e-4 max abs diff on random input. tflite2onnx is
# NOT reliable here (mangles the float16 weights and fails on the detector).
#
# tf2onnx needs TensorFlow, which has no Python 3.14 wheels — pin to 3.11.
# Requires `uv` (github.com/astral-sh/uv). Output: models/*.onnx.
set -euo pipefail
cd "$(dirname "$0")/.."

TASK=models/hand_landmarker.task
[ -f "$TASK" ] || { echo "missing $TASK — run the prototype once to fetch it"; exit 1; }

work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
unzip -o "$TASK" -d "$work" >/dev/null

convert() {  # <tflite-in-workdir> <onnx-out>
  uv run --python 3.11 \
    --with "tf2onnx==1.16.1" --with "tensorflow-cpu==2.15.1" \
    --with "numpy<2" --with "protobuf<5" \
    python -m tf2onnx.convert --tflite "$work/$1" --output "models/$2" --opset 13
}
convert hand_detector.tflite          hand_detector.onnx
convert hand_landmarks_detector.tflite hand_landmark.onnx

echo "wrote models/hand_detector.onnx and models/hand_landmark.onnx"
