# avt_car_bbox_replicate

Small Python utility that sends a local image to Replicate, runs a YOLO11n detection model, filters detections down to `car`, and returns the bounding box for the "main car" as JSON.

It uses plain HTTP with the Replicate API. No Replicate SDK is required.

## What this script is for

Use [`detect_main_car.py`](/Users/antropov/Desktop/avt_car_bbox_replicate/detect_main_car.py) when you want to:

- detect cars in a local image using a hosted YOLO model on Replicate
- select a single best car candidate from multiple detections
- get a simple machine-readable result like:

```json
{
  "bbox_xyxy": [120.4, 88.1, 911.7, 642.3],
  "confidence": 0.93
}
```

If no car is found, the script prints:

```json
{
  "bbox_xyxy": null,
  "confidence": null
}
```

## How the "main car" is chosen

The script:

1. parses all detections returned by the model
2. keeps only detections whose label is `car`
3. scores them by bounding-box area, with a smaller penalty for being farther from the image center
4. returns the highest-scoring car

In practice, this means the largest visible car usually wins, and center position is only used as a tie-breaker.

## Requirements

- Python `3.11.8`
- a Replicate API token in `REPLICATE_API_TOKEN`
- the `requests` package
- the `Pillow` package if you want automatic image-size detection and `--draw-output`

This repository already pins Python `3.11.8` in [`.tool-versions`](/Users/antropov/Desktop/avt_car_bbox_replicate/.tool-versions), and the instructions below use the same version with `pyenv`.

## Setup with pyenv

### 1. Install pyenv

On macOS with Homebrew:

```bash
brew install pyenv
```

Add this to `~/.zshrc` if you do not already have pyenv initialized:

```bash
export PYENV_ROOT="$HOME/.pyenv"
[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init - zsh)"
```

Reload your shell:

```bash
exec "$SHELL"
```

### 2. Install the required Python version

From this project directory:

```bash
pyenv install 3.11.8
pyenv local 3.11.8
python --version
```

`python --version` should show `Python 3.11.8`.

### 3. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install requests
pip install Pillow
```

## Configure the Replicate token

Export your token before running the script:

```bash
export REPLICATE_API_TOKEN=r8_your_token_here
```

## Usage

Basic command:

```bash
python detect_main_car.py /path/to/image.jpg
```

Recommended command when you know the image dimensions:

```bash
python detect_main_car.py /path/to/image.jpg --img-width 1920 --img-height 1080
```

Write an output image with a red rectangle around the detected main car:

```bash
python detect_main_car.py /path/to/b1.jpg --draw-output
```

That will write:

```text
/path/to/b1.bbox.jpg
```

You can also provide a custom output path:

```bash
python detect_main_car.py /path/to/b1.jpg --draw-output /tmp/b1-marked.jpg
```

Example with custom timeouts:

```bash
python detect_main_car.py /path/to/image.jpg \
  --img-width 1920 \
  --img-height 1080 \
  --wait 60 \
  --poll 1.0 \
  --deadline 180 \
  --http-timeout 90
```

## Command-line arguments

[`detect_main_car.py`](/Users/antropov/Desktop/avt_car_bbox_replicate/detect_main_car.py) accepts:

- `image_path`: path to the local image file
- `--version`: Replicate model version SHA to use
- `--wait`: synchronous wait time sent as `Prefer: wait=n` where `n` is clamped to `1..60`
- `--poll`: polling interval in seconds
- `--deadline`: total time limit for the prediction
- `--http-timeout`: per-request HTTP read timeout
- `--img-width`: image width, used if the model returns normalized coordinates
- `--img-height`: image height, used if the model returns normalized coordinates
- `--draw-output [PATH]`: write an annotated image with a red bounding box; if `PATH` is omitted, the output is `<input>.bbox<ext>`

## Important notes

- The script uploads the image as a Data URI, without resizing or conversion.
- It prints a warning if the local file is larger than `1 MB`, because Replicate recommends Data URI uploads mainly for smaller files.
- The create request uses `Prefer: wait=n`, so the client timeout must be at least as long as that wait. The script now automatically keeps the create-request read timeout above `--wait`.
- If Pillow is installed, the script can read the local image size automatically. Without Pillow, if the model returns normalized coordinates, you should pass `--img-width` and `--img-height`.
- `--draw-output` requires Pillow because the script uses it to render the red rectangle and save the annotated image.
- The default model version is hard-coded in the script. If you need a different Replicate model version, pass `--version`.

## Example workflow

```bash
cd /Users/antropov/Desktop/avt_car_bbox_replicate
pyenv local 3.11.8
source .venv/bin/activate
export REPLICATE_API_TOKEN=r8_your_token_here
python detect_main_car.py ./car.jpg --img-width 1920 --img-height 1080
```
