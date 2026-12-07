import os
import base64
import io
import urllib.request
import torch
import runpod
from PIL import Image
from diffusers import Flux2KleinPipeline

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"


def get_cached_model_path(model_id: str) -> str:
    """Resolves RunPod's pre-cached Hugging Face snapshot path for offline loading."""
    cache_dir = f"/runpod-volume/huggingface-cache/hub/models--{model_id.replace('/', '--')}"
    refs_main = os.path.join(cache_dir, "refs", "main")
    snapshots_dir = os.path.join(cache_dir, "snapshots")

    if os.path.exists(refs_main):
        with open(refs_main, "r") as f:
            commit_hash = f.read().strip()
        return os.path.join(snapshots_dir, commit_hash)

    if os.path.exists(snapshots_dir):
        snapshots = os.listdir(snapshots_dir)
        if snapshots:
            return os.path.join(snapshots_dir, snapshots[0])

    return model_id


MODEL_PATH = get_cached_model_path(MODEL_ID)

pipe = Flux2KleinPipeline.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    local_files_only=os.path.exists(MODEL_PATH),
)
pipe.to("cuda")


def load_image(source: str) -> Image.Image:
    """Loads an image from an HTTP(S) URL or a Base64 string."""
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
    else:
        if "," in source:
            source = source.split(",", 1)[1]
        data = base64.b64decode(source)
    return Image.open(io.BytesIO(data)).convert("RGB")


def fit_dimensions(img: Image.Image, max_side: int = 1024) -> tuple[int, int]:
    """Preserves room aspect ratio, capped at 1024px and snapped to multiples of 16."""
    w, h = img.size
    scale = min(max_side / max(w, h), 1.0)
    new_w = max(16, (int(w * scale) // 16) * 16)
    new_h = max(16, (int(h * scale) // 16) * 16)
    return new_w, new_h


def build_auto_prompt(products: list[dict]) -> str:
    """Automatically constructs a multi-reference placement prompt from product metadata."""
    placements = []
    for idx, item in enumerate(products, start=2):
        name = item.get("name", "product")
        zone = item.get("placement", "in a natural open spot on the floor")
        placements.append(f"place the {name} from image {idx} {zone}")

    joined = ", and ".join(placements)
    return (
        f"Keep the room, walls, floor, and existing furniture in image 1 unchanged. "
        f"Realistically {joined}, matched to the room's scale, perspective, and lighting "
        f"with natural contact shadows."
    )


def handler(job):
    job_input = job.get("input", {})
    room_src = job_input.get("room_image")
    products = job_input.get("products", [])

    if not room_src or not products:
        return {"error": "'room_image' and at least one item in 'products' are required."}

    room_img = load_image(room_src)
    ref_images = [room_img] + [load_image(p["image"]) for p in products]

    prompt = job_input.get("prompt") or build_auto_prompt(products)
    width, height = fit_dimensions(room_img, max_side=1024)
    steps = int(job_input.get("steps", 4))
    seed = job_input.get("seed")

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        image=ref_images,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=1.0,
        generator=generator,
    ).images[0]

    buffer = io.BytesIO()
    result.save(buffer, format="JPEG", quality=92)
    img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {
        "image_base64": img_b64,
        "width": width,
        "height": height,
    }


runpod.serverless.start({"handler": handler})
