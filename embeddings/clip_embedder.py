import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


class CLIPEmbedder:
    def __init__(self):
        self.device = "cpu"

        print("Loading CLIP model...")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.model.eval()
        print("Model loaded successfully!")

    def embed_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")

        with torch.no_grad():
            # 🔒 use vision model directly (no CLIP forward)
            vision_out = self.model.vision_model(
                pixel_values=inputs["pixel_values"].to(self.device)
            )
            pooled = vision_out.pooler_output  # (1, 768)

            # project to CLIP embedding space (512)
            feats = self.model.visual_projection(pooled)

            feats = feats / feats.norm(dim=-1, keepdim=True)

        return feats.squeeze().cpu().numpy()  # (512,)

    def embed_text(self, text):
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)

        with torch.no_grad():
            text_out = self.model.text_model(
                input_ids=inputs["input_ids"].to(self.device),
                attention_mask=inputs["attention_mask"].to(self.device)
            )
            pooled = text_out.pooler_output  # (1, 768)

            # project to same CLIP space (512)
            feats = self.model.text_projection(pooled)

            feats = feats / feats.norm(dim=-1, keepdim=True)

        return feats.squeeze().cpu().numpy()  # (512,)