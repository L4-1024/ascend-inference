### modified from https://modelers.cn/models/MindIE/GLM-Image
import torch
import argparse

from diffusers.pipelines.glm_image import GlmImagePipeline

from PIL import Image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="glm-image-test")
    parser.add_argument("--height", type=int, default=1152)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--sample_steps", type=int, default=30)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--ckpt_dir", type=str, default="ZhipuAI/GLM-Image")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--prompt", type=str, default="A cute comic-style typographic design featuring the word 'Taro' as the main element, rendered in a clean, bright pure white rounded font with a plump, soft letterform and a slight hand-drawn manga feel. The background is a gentle, delicate taro purple serving as the base color, presenting a soft misty gradient effect. Scattered around are light, playful cartoon elements such as small stars, hearts, and bubbles, creating an overall cheerful and sweet atmosphere.")
    parser.add_argument("--save_file", type=str, default="output_cond0.png")
    args = parser.parse_args()

    pipe = GlmImagePipeline.from_pretrained(
        args.ckpt_dir,
        torch_dtype=torch.bfloat16,
        device_map='npu',
    )
    image_path = args.image
    prompt = args.prompt
    if image_path == "":
        image = pipe(
            prompt=prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.sample_steps,
            guidance_scale=1.5,
            generator=torch.Generator(device='npu').manual_seed(args.base_seed),
        ).images[0]
    else:
        cond_image = Image.open(image_path).convert("RGB")
        image = pipe(
            prompt=prompt,
            image=[cond_image],
            height=args.height,
            width=args.width,
            num_inference_steps=args.sample_steps,
            guidance_scale=1.5,
            generator=torch.Generator(device='npu').manual_seed(args.base_seed),
        ).images[0]

    image.save(args.save_file)

if __name__ == "__main__":
    main()