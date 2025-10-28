from diffusers import StableDiffusionPipeline
import torch
import os
import matplotlib.pyplot as plt

local_model_path = r"D:\data\model\stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    local_model_path,
    torch_dtype=torch.float16,
    use_safetensors=True,
    safety_checker=None,
).to("cuda")

pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

output_dir = r"D:\data\model\stable-diffusion-v1-5\gen_img"
os.makedirs(output_dir, exist_ok=True)

counter = 1

try:
    while True:
        prompt = input("Enter your prompt: ").strip()
        if not prompt:
            print("Empty prompt, stopping generation.")
            break

        image = pipe(
            prompt=prompt,
            num_inference_steps=50,     
            guidance_scale=7.5,     
        ).images[0]

        filename = os.path.join(output_dir, f"sd15_gen_{counter:04d}.png")
        image.save(filename)

        plt.imshow(image)
        plt.axis("off")
        plt.title(f"Generated Image #{counter}")
        plt.show(block=False)
        counter += 1

except KeyboardInterrupt:
    print("\nGeneration stopped by user.")
