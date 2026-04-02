from diffusers.utils import load_image
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
import torch
def inpainting_image(image_path):
    mask_path = 'mask/0002.png'
    mask_image = load_image(mask_path)
    mask_image = mask_image.resize((512, 512))
    prompt = ''
    h, w = mask_image.size
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "/home/wh/sms/stable-diffusion-2-inpainting",
        torch_dtype=torch.float16,
    ).to("cuda")
    image_init = load_image(image_path)
    # image_init = image_init.resize((512, 512))
    image_inpaint = pipe(prompt=prompt, image=image_init, mask_image=mask_image, height=w, width=h).images[0]
    # image_inpaint = np.array(image_inpaint) / 255.

    # if not isinstance(image_inpaint, Image.Image):
    #     # 如果不是，可能是 NumPy 数组，需要转换回去
    #     image_inpaint = Image.fromarray((image_inpaint * 255).astype(np.uint8), mode="RGB")

    # 定义要保存的文件路径和名称
    output_filename = "inpaint_output.png"

    # 保存图像到指定路径
    image_inpaint.save(output_filename)
if __name__ == '__main__':
    inpainting_image('/home/wh/ywy/stegastamp/saved_encoded_images_1.10/encoded_1.png')