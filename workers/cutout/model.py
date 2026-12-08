"""Load trusted local BiRefNet weights and perform one CUDA inference per photo."""

import os
from importlib import import_module
from pathlib import Path

from PIL import Image

from .masks import Segmenter

_MODEL_FILES = ("birefnet.py", "BiRefNet_config.py", "config.json", "model.safetensors")


def load_segmenter(model_dir: Path) -> Segmenter:
    model_dir = model_dir.resolve()
    for filename in _MODEL_FILES:
        if not (model_dir / filename).is_file():
            raise RuntimeError(f"CUTOUT_MODEL_DIR must contain {filename}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    # Load the GPU libraries only in the production factory.
    torch = import_module("torch")
    transformers = import_module("transformers")
    transforms = import_module("torchvision.transforms")
    if not torch.cuda.is_available():
        raise RuntimeError("The cutout worker requires CUDA")
    model = transformers.AutoModelForImageSegmentation.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float16,
        bb_pretrained=False,
    )
    model.eval().to(device="cuda", dtype=torch.float16)
    preprocess = transforms.Compose(
        [
            transforms.Resize((1024, 1024), transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    def segment(source: Image.Image) -> Image.Image:
        with torch.inference_mode():
            batch = preprocess(source).unsqueeze(0).to(device="cuda", dtype=torch.float16)
            logits = model(batch)[-1][0, 0].float()
            if not torch.isfinite(logits).all().item():
                raise ValueError("BiRefNet returned non-finite logits")
            pixels = logits.sigmoid().mul(255).round().to(device="cpu", dtype=torch.uint8)
            return Image.fromarray(pixels.numpy())

    return segment
