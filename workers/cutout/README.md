# BiRefNet cutout worker

Run from the repository root with Python 3.12 and a CUDA-capable NVIDIA GPU. This
worker uses its own environment and imports the service's storage adapters from
`src`. Install a matching CUDA build of PyTorch and torchvision for your
driver. The examples use CUDA 12.8.

## Windows PowerShell

```powershell
py -3.12 -m venv workers/cutout/.venv
$cutoutPython = "workers/cutout/.venv/Scripts/python.exe"
& $cutoutPython -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $cutoutPython -m pip install -r workers/cutout/requirements.txt
# The worker shares the service's storage code; vendored contracts come first.
& $cutoutPython -m pip install ./vendor/elcode-contracts/python -e .
New-Item -ItemType Directory -Force var/objects | Out-Null
$env:PYTHONPATH = "src"
$env:CUTOUT_MODEL_DIR = "C:/models/birefnet"
$env:CONTENT_GEN_OBJECTS_DIR = "var/objects"
& $cutoutPython -m uvicorn workers.cutout.app:create_app --factory --port 8002 --workers 1
```

## Linux

```sh
python3.12 -m venv workers/cutout/.venv
cutout_python=workers/cutout/.venv/bin/python
"$cutout_python" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
"$cutout_python" -m pip install -r workers/cutout/requirements.txt
"$cutout_python" -m pip install ./vendor/elcode-contracts/python -e .
mkdir -p var/objects
export PYTHONPATH=src CUTOUT_MODEL_DIR=/opt/models/birefnet CONTENT_GEN_OBJECTS_DIR=var/objects
"$cutout_python" -m uvicorn workers.cutout.app:create_app --factory --port 8002 --workers 1
```

`CUTOUT_MODEL_DIR` must contain trusted copies of `birefnet.py`,
`BiRefNet_config.py`, `config.json` and `model.safetensors`. The worker loads
them offline. Set `CUTOUT_MODEL_VERSION` to the checkpoint revision for job
receipts. It defaults to `local`.

The worker runs one job at a time and keeps job state and request idempotency in
memory for the lifetime of the process. Masks follow the EXIF-oriented source
dimensions, scaled proportionally to a maximum edge of 4096 pixels. Sources
over 48 megapixels are rejected. Segment outputs are grayscale PNGs. Matte
outputs are grayscale PNGs with an alpha channel for the canvas renderer.

Set `IMAGE_WORKER_API_KEY` on the worker to require a bearer token. On the live
service, set `CONTENT_GEN_IMAGE_WORKER_CONFIG` to a copy of
`config/image-worker.example.toml` and enable its `api_key_env` setting with the
same token in the service environment. Set `CONTENT_GEN_IMAGE_CONFIG` alongside
it to use SovereignEG for generation and upscaling.

Use the same `CONTENT_GEN_OBJECTS_DIR` on both processes for local storage.
For S3, set `CONTENT_GEN_OBJECTS_BACKEND=s3`, `CONTENT_GEN_OBJECTS_BUCKET`,
`CONTENT_GEN_OBJECTS_REGION`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY`
on both. Set `AWS_SESSION_TOKEN` for temporary credentials and
`CONTENT_GEN_OBJECTS_ENDPOINT` for a custom S3-compatible endpoint.
