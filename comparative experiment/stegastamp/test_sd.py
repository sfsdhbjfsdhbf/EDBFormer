from diffusers import StableDiffusionImg2ImgPipeline
import torch
from diffusers.utils import load_image

image_path = '/home/wh/ywy/stegastamp/new_coco/COCO_train2014_000000055723.jpg'
prompt = 'Please change a suitable background for this image'
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
     "/home/wh/sms/stable-diffusion-2-inpainting",
    torch_dtype=torch.float16
).to("cuda")
image_init = load_image(image_path)
image_out = pipe(prompt=prompt, image=image_init, strength=0.75).images[0]
output_filename = "sdddd.png"

# 保存图像到指定路径
image_out.save(output_filename)