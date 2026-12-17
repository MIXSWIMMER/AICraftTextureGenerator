from io import BytesIO
import os
from typing import Optional

from diffusers import StableDiffusionPipeline
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel
import torch
import uvicorn

# ==========================================
# 1. НАСТРОЙКИ И ПУТИ
# ==========================================
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
LORA_PATH = "lora_voxel_textures/checkpoint-2500"  # Путь к папке с обученной LoRA (или оставьте None)
OUTPUT_DIR = "generated_textures"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_TARGET_SIZE = 32  # Итоговый размер текстуры (например, 16 или 32)

HOST = "127.0.0.1"
PORT = 8000

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. ВКЛЮЧЕНИЕ БЕСШОВНОСТИ (CIRCULAR PADDING)
# ==========================================
def enable_circular_padding(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            module.padding_mode = "circular"


# ==========================================
# 3. ИНИЦИАЛИЗАЦИЯ СЕРВЕРА И ЗАГРУЗКА МОДЕЛИ
# ==========================================
app = FastAPI(title="AICraft Local Texture Server")
pipe: Optional[StableDiffusionPipeline] = None


@app.on_event("startup")
def load_model():
    global pipe
    print(f"--> Загрузка Stable Diffusion на устройстве: {DEVICE}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        safety_checker=None,
    ).to(DEVICE)

    if LORA_PATH and os.path.exists(LORA_PATH):
        print(f"--> Загрузка весов LoRA из: {LORA_PATH}")
        pipe.load_lora_weights(LORA_PATH)
    else:
        print("--> LoRA не найдена или путь пуст, запуск без LoRA.")

    enable_circular_padding(pipe.unet)
    print("--> Модель готова к генерации!")


# ==========================================
# 4. МОДЕЛЬ ЗАПРОСА И ЭНДПОИНТ /generate
# ==========================================
class GenerateRequest(BaseModel):
    prompt: str = "solid fire, pixel art, 16x16 texture, voxel item style, seamless"
    negative_prompt: Optional[str] = None
    steps: int = 30
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    target_size: Optional[int] = DEFAULT_TARGET_SIZE  # None — вернуть 512x512, число — сжать NEAREST
    seed: Optional[int] = None
    save_on_server: bool = True


@app.post("/generate")
def generate_texture(req: GenerateRequest):
    if pipe is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")

    generator = None
    if req.seed is not None:
        generator = torch.Generator(device=DEVICE).manual_seed(req.seed)

    with torch.no_grad():
        # 1. Генерация полноразмерной картины (по умолчанию 512x512)
        image: Image.Image = pipe(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            num_inference_steps=req.steps,
            guidance_scale=req.guidance_scale,
            width=req.width,
            height=req.height,
            generator=generator,
        ).images[0]

        # 2. Опционально: уменьшение до нужного пиксельного размера без размытия
        final_image = image
        if req.target_size and req.target_size > 0:
            final_image = image.resize(
                (req.target_size, req.target_size),
                resample=Image.Resampling.NEAREST,
            )

        # 3. Опционально: сохранение копий на диск рядом с сервером
        if req.save_on_server:
            idx = len(os.listdir(OUTPUT_DIR)) + 1
            orig_path = os.path.join(OUTPUT_DIR, f"texture_{idx}_orig.png")
            image.save(orig_path)

            if req.target_size and req.target_size > 0:
                small_path = os.path.join(
                    OUTPUT_DIR, f"texture_{idx}_{req.target_size}x{req.target_size}.png"
                )
                final_image.save(small_path)

        # 4. Отдача готового PNG напрямую в ответ на HTTP-запрос
        buf = BytesIO()
        final_image.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)