#!/usr/bin/env python3
"""
Run ultralytics/yolo11n on Replicate via plain HTTP and return the "main car" bbox.

- Local file -> Data URI (no resizing/conversion).
- Prefer: wait=n where n must be 1..60.
- Poll urls.get until terminal state.
- Parse output["json_str"] and pick the main car (largest area, center tie-break).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
from pathlib import Path
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from PIL import Image, ImageDraw, ImageOps
except ImportError:
    Image = None
    ImageDraw = None
    ImageOps = None

API_BASE = "https://api.replicate.com/v1"
DEFAULT_VERSION = "5b5cd6ec47664a3194d03ae0bf514ed0a887003e2d466dd938a66faab9fe7875"  # from your docs snippet


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def center(self) -> Tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


def die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def load_local_env(path: Path) -> None:
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or key in os.environ:
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]

        os.environ[key] = value


def clamp_wait(wait_s: int) -> int:
    # Replicate requires Prefer: wait=n where n is 1..60.
    return max(1, min(60, int(wait_s)))


def guess_mime(path: str) -> str:
    mime = mimetypes.guess_type(path)[0]
    return mime or "application/octet-stream"


def file_to_data_uri(path: str) -> str:
    mime = guess_mime(path)
    with open(path, "rb") as f:
        b = f.read()
    b64 = base64.b64encode(b).decode("ascii")
    return f"data:{mime};base64,{b64}"


def request_timeout(timeout_s: int, *, min_read_s: float = 0.0) -> Tuple[float, float]:
    # `requests` accepts `(connect_timeout, read_timeout)`.
    # The create request can legitimately take up to `Prefer: wait=n`,
    # so its read timeout must not be shorter than that.
    connect_s = 10.0
    read_s = max(float(timeout_s), float(min_read_s))
    return (connect_s, read_s)


def image_size_from_file(path: str) -> Optional[Tuple[int, int]]:
    if Image is None or ImageOps is None:
        return None
    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        return img.size


def default_draw_output_path(image_path: str) -> str:
    p = Path(image_path)
    if p.suffix:
        return str(p.with_name(f"{p.stem}.bbox{p.suffix}"))
    return str(p.with_name(f"{p.name}.bbox"))


def draw_bbox_on_image(image_path: str, bbox: BBox, output_path: str) -> str:
    if Image is None or ImageDraw is None or ImageOps is None:
        die("Drawing output requires Pillow. Install it with: pip install Pillow", code=2)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        if out_path.suffix.lower() in (".jpg", ".jpeg") and img.mode != "RGB":
            img = img.convert("RGB")

        draw = ImageDraw.Draw(img)
        line_width = max(2, int(round(min(img.size) / 200)))
        draw.rectangle((bbox.x1, bbox.y1, bbox.x2, bbox.y2), outline="red", width=line_width)
        img.save(out_path)

    return str(out_path)


def post_prediction(token: str, version: str, data_uri: str, wait_s: int, timeout_s: int) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Prefer": f"wait={clamp_wait(wait_s)}",
    }
    payload = {
        "version": version,
        "input": {
            "image": data_uri,
            "return_json": True,
        },
    }
    try:
        r = requests.post(
            f"{API_BASE}/predictions",
            headers=headers,
            json=payload,
            timeout=request_timeout(timeout_s, min_read_s=clamp_wait(wait_s) + 10),
        )
    except requests.RequestException as e:
        die(
            "Create prediction request failed. "
            "Try increasing --http-timeout or lowering --wait. "
            f"Details: {e}",
            code=3,
        )
    if r.status_code >= 400:
        die(f"Create prediction failed: HTTP {r.status_code}: {r.text}", code=3)
    return r.json()


def get_prediction(token: str, get_url: str, timeout_s: int) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    try:
        r = requests.get(get_url, headers=headers, timeout=request_timeout(timeout_s))
    except requests.RequestException as e:
        die(f"Poll request failed. Try increasing --http-timeout. Details: {e}", code=4)
    if r.status_code >= 400:
        die(f"Poll failed: HTTP {r.status_code}: {r.text}", code=4)
    return r.json()


def poll_until_done(
    token: str,
    pred: Dict[str, Any],
    poll_s: float,
    deadline_s: int,
    timeout_s: int,
) -> Dict[str, Any]:
    start = time.time()
    get_url = (pred.get("urls") or {}).get("get")
    if not get_url:
        die("Prediction response missing urls.get; cannot poll.", code=5)

    while True:
        status = pred.get("status")
        if status in ("succeeded", "failed", "canceled"):
            return pred

        if time.time() - start > deadline_s:
            die(f"Timed out after {deadline_s}s waiting for prediction to finish.", code=6)

        time.sleep(poll_s)
        pred = get_prediction(token, get_url, timeout_s=timeout_s)


def norm_to_px(v: float, maxv: int) -> float:
    # If coords look normalized, scale. Otherwise treat as pixels.
    if 0.0 <= v <= 1.0:
        return v * maxv
    return v


def parse_boxes(json_str: str, img_w: int, img_h: int) -> List[BBox]:
    """
    ultralytics Results.to_json() commonly yields a list of dicts:
      {"name":"car", "confidence":0.8, "box":{"x1":..,"y1":..,"x2":..,"y2":..}}
    """
    data = json.loads(json_str)

    # Sometimes wrappers nest the list
    if isinstance(data, dict):
        for k in ("detections", "predictions", "results", "objects"):
            if isinstance(data.get(k), list):
                data = data[k]
                break

    if not isinstance(data, list):
        return []

    out: List[BBox] = []
    for det in data:
        if not isinstance(det, dict):
            continue
        label = str(det.get("name") or det.get("label") or det.get("class_name") or "")
        conf = float(det.get("confidence", det.get("conf", det.get("score", 0.0))) or 0.0)
        box = det.get("box")
        if isinstance(box, dict) and all(k in box for k in ("x1", "y1", "x2", "y2")):
            x1 = norm_to_px(float(box["x1"]), img_w)
            y1 = norm_to_px(float(box["y1"]), img_h)
            x2 = norm_to_px(float(box["x2"]), img_w)
            y2 = norm_to_px(float(box["y2"]), img_h)
            out.append(BBox(x1, y1, x2, y2, conf=conf, label=label))
    return out


def pick_main_car(cars: List[BBox], img_w: int, img_h: int) -> BBox:
    cx_img, cy_img = img_w / 2.0, img_h / 2.0
    img_area = img_w * img_h

    def score(b: BBox) -> float:
        cx, cy = b.center()
        dist = math.hypot((cx - cx_img) / img_w, (cy - cy_img) / img_h)
        return b.area - (0.15 * img_area) * dist  # area dominates, center breaks ties

    return max(cars, key=score)


def main() -> None:
    load_local_env(Path(__file__).resolve().with_name(".env"))

    ap = argparse.ArgumentParser()
    ap.add_argument("image_path", help="Path to local image (jpg/png/webp/...)")
    ap.add_argument("--version", default=DEFAULT_VERSION, help="Replicate model version SHA")
    ap.add_argument("--wait", type=int, default=60, help="Sync wait seconds (1..60)")
    ap.add_argument("--poll", type=float, default=1.0, help="Polling interval seconds")
    ap.add_argument("--deadline", type=int, default=180, help="Overall time limit seconds")
    ap.add_argument(
        "--http-timeout",
        type=int,
        default=90,
        help="Per-request HTTP read timeout seconds (create requests auto-respect --wait)",
    )
    ap.add_argument("--img-width", type=int, default=0, help="Image width for px conversion (optional)")
    ap.add_argument("--img-height", type=int, default=0, help="Image height for px conversion (optional)")
    ap.add_argument(
        "--draw-output",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Write an annotated image with a red bbox. Defaults to <image>.bbox<ext> if PATH is omitted.",
    )
    args = ap.parse_args()

    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        die("Set REPLICATE_API_TOKEN environment variable.", code=2)

    if not os.path.isfile(args.image_path):
        die(f"File not found: {args.image_path}", code=2)

    size_bytes = os.path.getsize(args.image_path)
    if size_bytes > 1_000_000:
        print(
            f"WARNING: file is {size_bytes/1_000_000:.2f}MB. Replicate recommends Data URI only for <1MB.",
            file=sys.stderr,
        )

    # Read file bytes as-is -> Data URI
    data_uri = file_to_data_uri(args.image_path)

    # Create prediction (sync wait up to 60s)
    pred = post_prediction(
        token=token,
        version=args.version,
        data_uri=data_uri,
        wait_s=args.wait,
        timeout_s=args.http_timeout,
    )

    # Poll if needed
    pred = poll_until_done(
        token=token,
        pred=pred,
        poll_s=args.poll,
        deadline_s=args.deadline,
        timeout_s=args.http_timeout,
    )

    if pred.get("status") != "succeeded":
        die(f"Prediction failed. status={pred.get('status')} error={pred.get('error')}", code=7)

    output = pred.get("output")
    if not isinstance(output, dict) or "json_str" not in output:
        die(f"Unexpected output format: {output}", code=8)

    img_w = int(args.img_width)
    img_h = int(args.img_height)
    if img_w <= 0 or img_h <= 0:
        detected_size = image_size_from_file(args.image_path)
        if detected_size is not None:
            img_w, img_h = detected_size
        else:
            # Best effort: if model returns pixel coords already, it’s fine.
            # If it returns normalized coords, you should provide dimensions.
            img_w, img_h = 1, 1

    boxes = parse_boxes(output["json_str"], img_w, img_h)
    cars = [b for b in boxes if b.label.lower() == "car"]

    if not cars:
        if args.draw_output is not None:
            print("No car detected; no annotated image written.", file=sys.stderr)
        print(json.dumps({"bbox_xyxy": None, "confidence": None}, indent=2))
        return

    main_car = pick_main_car(cars, img_w, img_h)

    if args.draw_output is not None:
        out_path = args.draw_output or default_draw_output_path(args.image_path)
        written_path = draw_bbox_on_image(args.image_path, main_car, out_path)
        print(f"Wrote annotated image: {written_path}", file=sys.stderr)

    print(
        json.dumps(
            {
                "bbox_xyxy": [main_car.x1, main_car.y1, main_car.x2, main_car.y2],
                "confidence": main_car.conf,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
