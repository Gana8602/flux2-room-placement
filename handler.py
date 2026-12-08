import os
import base64
import io
import urllib.request
import torch
import runpod
from PIL import Image, ImageOps
from diffusers import Flux2KleinPipeline

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"


def get_cached_model_path(model_id: str) -> str:
    """Resolves RunPod's pre-cached Hugging Face snapshot path if valid, else returns model_id."""
    cache_dir = f"/runpod-volume/huggingface-cache/hub/models--{model_id.replace('/', '--')}"
    refs_main = os.path.join(cache_dir, "refs", "main")
    snapshots_dir = os.path.join(cache_dir, "snapshots")

    if os.path.exists(refs_main):
        with open(refs_main, "r") as f:
            commit_hash = f.read().strip()
        candidate = os.path.join(snapshots_dir, commit_hash)
        if os.path.isdir(candidate) and os.path.exists(
            os.path.join(candidate, "model_index.json")
        ):
            return candidate

    if os.path.isdir(snapshots_dir):
        for snap in os.listdir(snapshots_dir):
            candidate = os.path.join(snapshots_dir, snap)
            if os.path.isdir(candidate) and os.path.exists(
                os.path.join(candidate, "model_index.json")
            ):
                return candidate

    return model_id


MODEL_PATH = get_cached_model_path(MODEL_ID)
IS_LOCAL_CACHE = MODEL_PATH != MODEL_ID and os.path.isdir(MODEL_PATH)

pipe = Flux2KleinPipeline.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    local_files_only=IS_LOCAL_CACHE,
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
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def fit_dimensions(img: Image.Image, max_side: int = 1024) -> tuple[int, int]:
    """Preserves room aspect ratio, capped at 1024px and snapped to multiples of 16."""
    w, h = img.size
    scale = min(max_side / max(w, h), 1.0)
    new_w = max(16, (int(w * scale) // 16) * 16)
    new_h = max(16, (int(h * scale) // 16) * 16)
    return new_w, new_h


def build_auto_prompt(products: list[dict]) -> str:
    """Universal prompt that places each product strictly once with distinct zones."""
    n = len(products)
    if n == 1:
        name = products[0].get("name", "product")
        return (
            f"Keep the existing room architecture, walls, floor, lighting, and current furniture "
            f"in image 1 completely unchanged. Place STRICTLY ONE single copy of the {name} from image 2 "
            f"into a suitable open spot in the room, scaled realistically to room proportions, "
            f"aligned with perspective, and grounded with natural contact shadows. "
            f"Count requirement: exactly 1 copy of the product from image 2—do NOT duplicate it or place 2 copies."
        )

    zone_hints = [
        "in the left open area",
        "in the center or right open area well separated from image 2",
        "in its functional wall, ceiling, or accent position",
        "in a distinct non-overlapping space",
    ]
    bullet_lines = []
    for idx, item in enumerate(products, start=2):
        name = item.get("name", "product")
        zone = zone_hints[min(idx - 2, len(zone_hints) - 1)]
        bullet_lines.append(f"- image {idx} ({name}): place strictly ONCE {zone}.")
    plan = " ".join(bullet_lines)

    return (
        f"Keep the existing room architecture, walls, floor, lighting, and current furniture "
        f"in image 1 completely unchanged. You MUST place ALL {n} distinct products listed below, "
        f"each appearing EXACTLY ONCE in a separate non-overlapping position with realistic scale, "
        f"perspective, ambient lighting, and natural contact shadows: {plan} "
        f"Mandatory check: all {n} items from image 2 through image {n + 1} must be clearly visible "
        f"together—never omit any of the {n} products and never repeat or duplicate any item."
    )


def _describe_point(point: dict | None) -> str:
    """Converts normalized (x, y) in [0, 1] into a clear spatial description."""
    if not isinstance(point, dict):
        return ""
    try:
        x = float(point.get("x", 0.5))
        y = float(point.get("y", 0.5))
    except (TypeError, ValueError):
        return ""

    horiz = "left" if x < 0.35 else ("right" if x > 0.65 else "center")
    vert = "top" if y < 0.35 else ("bottom" if y > 0.65 else "middle")
    return (
        f"located at the {vert}-{horiz} area of the image "
        f"(x={round(x * 100)}%, y={round(y * 100)}%)"
    )


def build_replace_prompt(
    target_name: str,
    replacement_products: list[dict],
    replace_point: dict | None = None,
) -> str:
    """Prompt that replaces only the selected product at the marked image spot."""
    new_name = replacement_products[0].get("name", "product")
    loc = _describe_point(replace_point)
    location_clause = f" {loc}" if loc else ""
    return (
        f"Keep the entire room in image 1—including architecture, walls, floor, lighting, "
        f"and all other furniture—completely unchanged. "
        f"Replace only the {target_name}{location_clause} in image 1 with the {new_name} "
        f"from image 2, matching the exact position, scale, perspective, contact shadows, "
        f"and ambient lighting. Do not duplicate any item."
    )


def build_styled_room_prompt(products: list[dict]) -> str:
    """Generates a cohesive styled room with every selected product strictly once."""
    n = len(products)
    if n == 1:
        name = products[0].get("name", "product")
        return (
            f"Create a photorealistic, modern, warmly lit interior room scene featuring STRICTLY ONE "
            f"single copy of the {name} from image 1 as the centerpiece. Preserve its exact design, "
            f"colors, materials, and proportions with natural daylight, realistic textures, and soft "
            f"contact shadows. Do NOT duplicate the item."
        )

    zone_hints = [
        "on the left/center area",
        "on the right/adjacent area without overlapping",
        "in its natural wall, ceiling, or accent placement",
        "in a separate balanced space",
    ]
    bullet_lines = []
    for idx, item in enumerate(products, start=1):
        name = item.get("name", "product")
        zone = zone_hints[min(idx - 1, len(zone_hints) - 1)]
        bullet_lines.append(f"- image {idx} ({name}): place strictly ONCE {zone}.")
    plan = " ".join(bullet_lines)

    return (
        f"Create a photorealistic, modern, warmly lit interior room scene showcasing ALL {n} "
        f"distinct products below, each placed EXACTLY ONCE in separate non-overlapping positions "
        f"with preserved design, colors, materials, realistic scale, and natural shadows: {plan} "
        f"Every single one of the {n} products from image 1 through image {n} must appear clearly "
        f"once—never skip any item and never duplicate any item."
    )


def handler(job):
    job_input = job.get("input", {})
    room_src = job_input.get("room_image")
    products = job_input.get("products", [])

    if not products:
        return {"error": "At least one item in 'products' is required."}

    mode = job_input.get("mode", "place")
    replace_target = job_input.get("replace_target", "")
    replace_point = job_input.get("replace_point")

    if room_src:
        room_img = load_image(room_src)
        ref_images = [room_img] + [load_image(p["image"]) for p in products]
        width, height = fit_dimensions(room_img, max_side=1024)
        if job_input.get("prompt"):
            prompt = job_input["prompt"]
        elif mode == "replace" and replace_target:
            prompt = build_replace_prompt(replace_target, products, replace_point)
        else:
            prompt = build_auto_prompt(products)
    else:
        ref_images = [load_image(p["image"]) for p in products]
        width, height = 1024, 768
        if job_input.get("prompt"):
            prompt = job_input["prompt"]
        else:
            prompt = build_styled_room_prompt(products)
    steps = int(job_input.get("steps", 6))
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
