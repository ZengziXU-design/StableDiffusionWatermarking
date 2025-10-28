from diffusers import StableDiffusionPipeline

model_id = "sd-legacy/stable-diffusion-v1-5"
save_path = "D:/data/model/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype="auto")
pipe.save_pretrained(save_path)
