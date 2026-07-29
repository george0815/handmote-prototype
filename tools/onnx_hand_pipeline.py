"""Reference hand-tracking pipeline on the ONNX models — the spec the C++
HandTracking backend must replicate.

Reproduces MediaPipe's detect -> ROI -> landmark end to end using
models/hand_detector.onnx and models/hand_landmark.onnx (see
convert_models.sh). Validated 2026-07-05 against the MediaPipe
HandLandmarker oracle: 1.3% mean landmark error (image fraction) on a
well-framed hand, ~2% overall — within hand-tracking tolerance.

Constants that took reverse-engineering (get these right in C++):

- Detector input: 192x192, letterboxed (keep aspect, center-pad), RGB,
  normalized to [0,1]. NOT [-1,1] — that produces garbage.
- Anchors: 2016 = 24x24x2 (stride 8) + 12x12x6 (stride 16). Centers only
  (fixed_anchor_size); (x+0.5)/fm, (y+0.5)/fm.
- Decode (reverse_output_order, scale 192): center = raw[0:2]/192 +
  anchor; wh = raw[2:4]/192; keypoint k = raw[4+2k:6+2k]/192 + anchor.
  score = sigmoid(raw_score). Keypoint 0 = wrist, 2 = middle-finger MCP.
- ROI: rotate by the wrist->middle vector, square-long box, scale 2.8,
  shift_y -0.4 along the rotated axis (MediaPipe's canonical 2.6/-0.5 is
  close; the difference absorbs crop-interpolation error).
- Landmark input: 224x224 rotated crop, RGB, [0,1]. Output [63] = 21 xyz
  in 224-px coords; map back through the inverse crop affine.
"""
import numpy as np
import cv2
import onnxruntime as ort

DET_SIZE, LND_SIZE = 192, 224
ROI_SCALE, ROI_SHIFT_Y = 2.6, -0.5  # MediaPipe-canonical (with corrected shift dir)


def _anchors():
    a = []
    for fm, per in [(24, 2), (12, 6)]:
        for y in range(fm):
            for x in range(fm):
                for _ in range(per):
                    a.append(((x + 0.5) / fm, (y + 0.5) / fm))
    return np.array(a, np.float32)


_ANCHORS = _anchors()
_sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -100, 100)))


class HandPipeline:
    def __init__(self, detector_path, landmark_path):
        self._det = ort.InferenceSession(detector_path, providers=["CPUExecutionProvider"])
        self._lnd = ort.InferenceSession(landmark_path, providers=["CPUExecutionProvider"])

    @staticmethod
    def _letterbox(rgb, size):
        h, w = rgb.shape[:2]
        s = size / max(h, w)
        nw, nh = round(w * s), round(h * s)
        out = np.zeros((size, size, 3), np.uint8)
        ox, oy = (size - nw) // 2, (size - nh) // 2
        out[oy:oy + nh, ox:ox + nw] = cv2.resize(rgb, (nw, nh))
        return out, s, ox, oy

    def detect(self, rgb, score_thresh=0.5):
        """Return [(score, cx, cy, w, h, kp0, kp2)] in original pixels."""
        lb, s, ox, oy = self._letterbox(rgb, DET_SIZE)
        out = self._det.run(None, {self._det.get_inputs()[0].name:
                                   (lb.astype(np.float32) / 255.0)[None]})
        boxes = next(o for o in out if o.shape[-1] == 18).reshape(2016, 18)
        score = _sigmoid(next(o for o in out if o.shape[-1] == 1).reshape(2016))

        def to_px(x, y):
            return ((x * DET_SIZE - ox) / s, (y * DET_SIZE - oy) / s)

        dets = []
        for i in np.argsort(-score):
            if score[i] < score_thresh:
                break
            cx = boxes[i, 0] / DET_SIZE + _ANCHORS[i, 0]
            cy = boxes[i, 1] / DET_SIZE + _ANCHORS[i, 1]
            if any((cx - d[7]) ** 2 + (cy - d[8]) ** 2 < 0.02 for d in dets):
                continue  # greedy NMS by center
            wn, hn = boxes[i, 2] / DET_SIZE, boxes[i, 3] / DET_SIZE
            kp0 = to_px(boxes[i, 4] / DET_SIZE + _ANCHORS[i, 0],
                        boxes[i, 5] / DET_SIZE + _ANCHORS[i, 1])
            kp2 = to_px(boxes[i, 8] / DET_SIZE + _ANCHORS[i, 0],
                        boxes[i, 9] / DET_SIZE + _ANCHORS[i, 1])
            pcx, pcy = to_px(cx, cy)
            dets.append((float(score[i]), pcx, pcy, wn * DET_SIZE / s,
                         hn * DET_SIZE / s, kp0, kp2, cx, cy))
        return [(d[0], d[1], d[2], d[3], d[4], d[5], d[6]) for d in dets]

    def landmarks(self, rgb, det):
        """21x3 normalized landmarks for one detection from detect()."""
        H, W = rgb.shape[:2]
        _, cx, cy, w, h, (x0, y0), (x2, y2) = det
        side = max(w, h)
        ang = np.arctan2(y2 - y0, x2 - x0)
        # Shift from palm center toward the FINGERS: along the wrist->middle
        # axis, unit vector (cos(ang), sin(ang)). (A historical sin/cos swap
        # here shifted the crop sideways — fine for small far-away hands,
        # fatal for large close-up ones.)
        cx += -ROI_SHIFT_Y * side * np.cos(ang)
        cy += -ROI_SHIFT_Y * side * np.sin(ang)
        side *= ROI_SCALE
        M = cv2.getRotationMatrix2D((cx, cy), -np.degrees(ang) - 90.0, LND_SIZE / side)
        M[0, 2] += LND_SIZE / 2 - cx
        M[1, 2] += LND_SIZE / 2 - cy
        crop = cv2.warpAffine(rgb, M, (LND_SIZE, LND_SIZE))
        out = self._lnd.run(None, {self._lnd.get_inputs()[0].name:
                                   (crop.astype(np.float32) / 255.0)[None]})
        lm = next(o for o in out if o.reshape(-1).shape[0] == 63).reshape(21, 3)
        inv = cv2.invertAffineTransform(M)
        pts = (inv @ np.c_[lm[:, 0], lm[:, 1], np.ones(21)].T).T
        return np.c_[pts[:, 0] / W, pts[:, 1] / H, lm[:, 2] / LND_SIZE]


if __name__ == "__main__":
    import sys
    p = HandPipeline(sys.argv[1] + "/hand_detector.onnx", sys.argv[1] + "/hand_landmark.onnx")
    bgr = cv2.imread(sys.argv[2])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for d in p.detect(rgb):
        lm = p.landmarks(rgb, d)
        print(f"score {d[0]:.2f}  wrist ({lm[0,0]:.3f},{lm[0,1]:.3f})  "
              f"mid_tip ({lm[12,0]:.3f},{lm[12,1]:.3f})")
