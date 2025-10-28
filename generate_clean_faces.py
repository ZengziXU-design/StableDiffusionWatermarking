import os
import json
import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm

# ======================================
# Path Set
# ======================================
MODEL_PATH = r"D:\data\model\stable-diffusion-v1-5"
OUTPUT_DIR = r"D:\data\dataset\clean"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ======================================
# Initialize pipeline
# ======================================
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    use_safetensors=True,
    safety_checker=None,
).to("cuda")

pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

# ======================================
# 100 Human Portrait Prompts
# ======================================
prompts = [
    # 1–20: 
    "a portrait photo of a young woman with brown hair and soft lighting",
    "a portrait of a smiling man in a white shirt, high detail",
    "a headshot of an Asian woman, studio background, soft light",
    "a photo of an African man wearing glasses, professional lighting",
    "a portrait of a blonde woman with blue eyes, cinematic lighting",
    "a portrait of a man with short black hair, neutral background",
    "a close-up photo of a woman with freckles, soft focus",
    "a photo of a man in a suit, corporate headshot, studio light",
    "a portrait of a woman with curly red hair, soft natural light",
    "a portrait of a man with a beard, outdoor sunlight, shallow depth of field",
    "a photo of a woman with long dark hair, neutral background, smile",
    "a photo of a man with glasses and short brown hair, smiling naturally",
    "a portrait of an old man with wrinkles, detailed lighting",
    "a photo of an old woman smiling, natural soft light",
    "a portrait of a young man with dark skin and afro hairstyle",
    "a headshot of a middle-aged Asian man, studio portrait",
    "a portrait of a woman wearing a black turtleneck, photography lighting",
    "a photo of a young woman with ponytail and natural smile",
    "a portrait of a man with a shaved head, clean background",
    "a photo of a woman with short platinum hair, fashion lighting",

    # 21–40: 
    "a portrait of a man lit by golden hour sunlight, outdoor background",
    "a portrait of a woman in front of a window, natural daylight",
    "a side profile of a woman with long hair, cinematic light",
    "a man looking slightly to the left, professional portrait lighting",
    "a woman with rim light on her hair, detailed studio portrait",
    "a close-up of a man under cool bluish light, photography setup",
    "a portrait of a woman with a hat, neutral background",
    "a man wearing headphones, relaxed smile, warm tone light",
    "a woman wearing glasses, office lighting, neutral tones",
    "a headshot of a man with backlight from the sun",
    "a portrait of a woman wearing earrings, shallow depth of field",
    "a young man in natural park background, daytime portrait",
    "a woman with subtle makeup, high-quality portrait",
    "a smiling man under indoor light, professional photo",
    "a woman with long wavy hair, photography lighting",
    "a headshot of a man in black shirt, cinematic tone",
    "a photo of a woman wearing blue dress, soft natural light",
    "a woman laughing, candid portrait, photography lighting",
    "a man wearing a brown jacket, half-length portrait",

    # 41–60: 
    "a Japanese woman with black hair, traditional kimono, portrait photo",
    "an Indian man in white kurta smiling, professional photo",
    "a Latin American woman in studio lighting, portrait",
    "a Caucasian man with blue eyes, cinematic portrait",
    "an African-American woman smiling with curly hair, soft light",
    "a Middle Eastern man with beard, portrait, warm lighting",
    "a Korean woman with long straight hair, headshot",
    "a European man with glasses and gray hair, professional portrait",
    "a young woman outdoors with soft golden sunlight",
    "a young man outdoors under shade, natural background",
    "a woman in an office background, smiling portrait",
    "a man standing near a window, soft light portrait",
    "a portrait of a woman with pink lipstick, studio photo",
    "a photo of a man with cross arms, confident expression",
    "a woman with light makeup, neutral tone photo",
    "a man with white hair and mustache, formal portrait",
    "a woman with black turtleneck, minimal style",
    "a man in casual shirt, indoor photo, soft background",
    "a woman in front of gray backdrop, simple composition",
    "a man with side lighting, high-quality portrait",

    # 61–80: 
    "a woman portrait with bookshelf background, natural light",
    "a man portrait with plants behind, warm tone",
    "a woman portrait outdoors, shallow depth of field",
    "a man portrait near window light, professional tone",
    "a woman portrait in art studio, daylight lighting",
    "a man portrait in home office, photography lighting",
    "a woman portrait near gray wall, soft lighting",
    "a man portrait against blue background, high detail",
    "a woman portrait outdoors under tree shade",
    "a man portrait indoors with yellow light",
    "a woman portrait by a white curtain, cinematic light",
    "a man portrait near brick wall background",
    "a woman portrait close-up with bokeh effect",
    "a man portrait sitting on chair, relaxed posture",
    "a woman portrait with city night lights bokeh",
    "a man portrait with neon lights, cinematic portrait",
    "a woman portrait with warm studio light setup",
    "a man portrait close-up with moody tone",
    "a woman portrait in casual outfit, minimal background",
    "a man portrait outdoors at dusk, soft light",

    # 81–100: 
    "a woman laughing naturally, portrait photo",
    "a man smiling confidently, studio lighting",
    "a woman portrait in sunlight with lens flare",
    "a man portrait outdoors with blue sky",
    "a woman portrait with a soft smile, shallow DOF",
    "a man portrait in photography studio, high detail",
    "a woman portrait under soft cloudy daylight",
    "a man portrait with reflective glasses, cinematic style",
    "a woman portrait with artistic lighting setup",
    "a man portrait under strong directional light",
    "a woman portrait with colorful scarf, natural light",
    "a man portrait with vintage tone, warm light",
    "a woman portrait with side profile, soft light",
    "a man portrait with clean shaved face, close-up photo",
    "a woman portrait under fluorescent indoor light",
    "a man portrait under cool blue light",
    "a woman portrait outdoors with warm tone",
    "a man portrait under mixed color lighting",
    "a woman portrait smiling with bright background",
    "a man portrait smiling under soft light",
]

# ======================================
# Start Image Generation
# ======================================
metadata = []
print(f"Generating {len(prompts)} clean portrait images...")

for i, prompt in enumerate(tqdm(prompts, desc="Generating")):
    image = pipe(prompt, num_inference_steps=25, guidance_scale=7.5).images[0]
    filename = f"img{i+1:03d}.png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    image.save(filepath)
    metadata.append({"file_name": filename, "text": prompt})

# ======================================
# Save metadata.jsonl
# ======================================
meta_path = os.path.join(OUTPUT_DIR, "metadata.jsonl")
with open(meta_path, "w", encoding="utf-8") as f:
    for item in metadata:
        f.write(json.dumps(item) + "\n")

print(f"\nDone! Generated {len(prompts)} images to: {OUTPUT_DIR}")
print(f"Metadata saved at: {meta_path}")
