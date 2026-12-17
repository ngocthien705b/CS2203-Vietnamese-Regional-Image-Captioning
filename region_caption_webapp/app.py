import os
import io
import base64
from typing import Optional

import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from transformers import (
    ViTModel,
    ViTImageProcessor,
    AutoTokenizer,
    GPT2LMHeadModel,
    GPT2Config
)

# ==========================================
# 1. ĐỊNH NGHĨA KIẾN TRÚC MÔ HÌNH
# ==========================================
class DualViTGPT2(nn.Module):
    def __init__(self, vit_model_name: str, gpt2_model_name: str):
        super().__init__()
        self.global_vit = ViTModel.from_pretrained(vit_model_name)
        self.local_vit = ViTModel.from_pretrained(vit_model_name)
        
        gpt_config = GPT2Config.from_pretrained(gpt2_model_name)
        gpt_config.add_cross_attention = True
        self.decoder = GPT2LMHeadModel.from_pretrained(gpt2_model_name, config=gpt_config)
        
        vit_hidden = self.global_vit.config.hidden_size
        gpt_hidden = gpt_config.n_embd
        
        self.region_type_embeddings = nn.Embedding(2, vit_hidden)
        self.visual_projection = nn.Linear(vit_hidden, gpt_hidden) if vit_hidden != gpt_hidden else nn.Identity()
    # end def

    def encode_images(self, global_pixel_values: torch.Tensor, local_pixel_values: torch.Tensor):
        batch_size = global_pixel_values.size(0)
        global_embeds = self.global_vit(pixel_values=global_pixel_values).last_hidden_state
        local_embeds = self.local_vit(pixel_values=local_pixel_values).last_hidden_state
        
        global_type_ids = torch.zeros((batch_size, global_embeds.size(1)), dtype=torch.long, device=global_embeds.device)
        local_type_ids = torch.ones((batch_size, local_embeds.size(1)), dtype=torch.long, device=local_embeds.device)
        
        global_embeds = global_embeds + self.region_type_embeddings(global_type_ids)
        local_embeds = local_embeds + self.region_type_embeddings(local_type_ids)
        
        fused_embeds = torch.cat([global_embeds, local_embeds], dim=1)
        return self.visual_projection(fused_embeds)
    # end def

    @torch.inference_mode()
    def generate(self, global_pixel_values: torch.Tensor, local_pixel_values: torch.Tensor, tokenizer, max_length=48, num_beams=3):
        self.eval()
        encoder_hidden_states = self.encode_images(global_pixel_values, local_pixel_values)
        batch_size = global_pixel_values.size(0)
        
        input_ids = torch.full((batch_size, 1), tokenizer.bos_token_id, dtype=torch.long, device=global_pixel_values.device)
        generated_ids = self.decoder.generate(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            max_length=max_length,
            num_beams=num_beams,
            no_repeat_ngram_size=2,
            length_penalty=0.8,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    # end def
# end class

# ==========================================
# 2. QUẢN LÝ NẠP MODEL (LAZY SINGLETON)
# ==========================================
class ModelManager:
    def __init__(self, checkpoint_dir: str = os.path.join(".", "best_checkpoint")):
        self.checkpoint_dir = checkpoint_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[DualViTGPT2] = None
        self.vit_processor: Optional[ViTImageProcessor] = None
        self.tokenizer: Optional[AutoTokenizer] = None
    # end def

    def ensure_loaded(self):
        """Chỉ nạp model checkpoint nếu chưa tồn tại trong bộ nhớ"""
        if self.model is not None:
            return

        print(f"Đang nạp model checkpoint lần đầu lên thiết bị: {self.device}...")
        preprocessors_dir = os.path.join(self.checkpoint_dir, "preprocessors")
        ckpt_path = os.path.join(self.checkpoint_dir, "best_model.pt")

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Không tìm thấy file checkpoint tại: {ckpt_path}")

        self.vit_processor = ViTImageProcessor.from_pretrained(preprocessors_dir, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(preprocessors_dir, local_files_only=True)

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        train_cfg = checkpoint["config"]

        model = DualViTGPT2(train_cfg["vit_name"], train_cfg["gpt2_name"])
        model.decoder.resize_token_embeddings(len(self.tokenizer))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.decoder.tie_weights()
        model.to(self.device)
        model.eval()

        self.model = model
        print("Nạp model thành công!")
    # end def
# end class

model_manager = ModelManager(checkpoint_dir=os.path.join(".", "best_checkpoint"))

# ==========================================
# 3. HÀM XỬ LÝ ẢNH MASK & API FASTAPI
# ==========================================
def create_masked_image(image: Image.Image, x1: float, y1: float, x2: float, y2: float) -> Image.Image:
    img_w, img_h = image.size
    left = max(0, min(int(round(x1)), int(round(x2))))
    top = max(0, min(int(round(y1)), int(round(y2))))
    right = min(img_w, max(int(round(x1)), int(round(x2))))
    bottom = min(img_h, max(int(round(y1)), int(round(y2))))

    if right <= left:
        right = min(img_w, left + 1)
    if bottom <= top:
        bottom = min(img_h, top + 1)

    black_bg = Image.new("RGB", (img_w, img_h), (0, 0, 0))
    cropped = image.crop((left, top, right, bottom))
    black_bg.paste(cropped, (left, top))
    return black_bg
# end def

def image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")
# end def

app = FastAPI(title="Vietnamese Region Image Captioning")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/caption")
async def generate_region_caption(
    file: UploadFile = File(...),
    x1: float = Form(...),
    y1: float = Form(...),
    x2: float = Form(...),
    y2: float = Form(...)
):
    try:
        # 1. Nạp model nếu chưa có
        model_manager.ensure_loaded()

        # 2. Đọc ảnh gốc và tạo ảnh masked
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        masked_image = create_masked_image(image, x1, y1, x2, y2)

        # 3. Tiền xử lý tensor
        global_pixels = model_manager.vit_processor(images=image, return_tensors="pt").pixel_values.to(model_manager.device)
        local_pixels = model_manager.vit_processor(images=masked_image, return_tensors="pt").pixel_values.to(model_manager.device)

        # 4. Sinh câu mô tả
        caption = model_manager.model.generate(
            global_pixels,
            local_pixels,
            model_manager.tokenizer,
            max_length=48,
            num_beams=3
        )

        return {
            "status": "success",
            "caption": caption,
            "masked_image_preview": image_to_base64(masked_image),
            "bbox_used": [round(x1), round(y1), round(x2), round(y2)]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))