import torch
import os
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights
from transformers import BertModel, BertTokenizer
import ssl

# --- HACK: Bỏ qua xác thực SSL (Fix lỗi mạng trên MacOS) ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context
# -----------------------------------------------------------

class VisualEncoder(nn.Module):
    def __init__(self, pretrained_path=None, freeze_layers=False):
        super(VisualEncoder, self).__init__()
        
        # 1. Khởi tạo ResNet50 gốc
        # Lưu ý: Ta không cần weights=ImageNet nữa nếu đã có weights riêng, 
        # nhưng cứ để default để tránh lỗi khởi tạo.
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # 2. LOAD TRỌNG SỐ CHUYÊN GIA (QUAN TRỌNG)
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"🔄 Loading Plant Expert Weights from {pretrained_path}...")
            # Load checkpoint
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            # Xử lý sự khác biệt về Key (File cũ lưu dạng 'backbone.layer1...', ta cần bỏ chữ 'backbone.')
            state_dict = {}
            for k, v in checkpoint.items():
                if k.startswith("backbone.") and "fc" not in k: # Bỏ lớp FC cuối cùng
                    new_key = k.replace("backbone.", "")
                    state_dict[new_key] = v
            
            # Load vào model ResNet tạm
            msg = resnet.load_state_dict(state_dict, strict=False)
            print(f"✅ Weights Loaded! Missing keys (expect fc): {len(msg.missing_keys)}")
        else:
            print("⚠️ No pretrained path found. Using ImageNet weights (Sub-optimal).")

        # 3. Cắt bỏ lớp FC cuối cùng để lấy Features (2048 chiều)
        modules = list(resnet.children())[:-1]
        self.backbone = nn.Sequential(*modules)
        
        # 4. Freeze/Unfreeze tùy chiến thuật
        if freeze_layers:
            for param in self.backbone.parameters():
                param.requires_grad = False
            
    def forward(self, images):
        features = self.backbone(images)
        return features.view(features.size(0), -1)

class TextEncoder(nn.Module):
    def __init__(self, model_name='bert-base-uncased', freeze_layers=True):
        super(TextEncoder, self).__init__()
        print(f"Loading BERT ({model_name})...")
        self.bert = BertModel.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        if freeze_layers:
            for param in self.bert.parameters():
                param.requires_grad = False
            print("-> BERT backbone frozen.")
            
    def forward(self, text_list):
        # 1. Tokenize (Mặc định tạo ra tensor trên CPU)
        inputs = self.tokenizer(text_list, return_tensors="pt", 
                                padding=True, truncation=True, max_length=128)
        
        # 2. --- FIX LỖI MPS Ở ĐÂY ---
        # Tự động xác định device mà BERT đang chạy (MPS hoặc CPU)
        device = self.bert.device 
        # Chuyển tất cả input (input_ids, attention_mask...) sang device đó
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 3. Đưa vào BERT
        outputs = self.bert(**inputs)
        
        return outputs.last_hidden_state[:, 0, :]

# --- UNIT TEST ---
if __name__ == "__main__":
    # Test nhanh xem fix có chạy không
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Testing on device: {device}")
    
    txt_enc = TextEncoder().to(device)
    dummy_texts = ["Tomato Late Blight", "Yellow leaves"]
    
    try:
        txt_out = txt_enc(dummy_texts)
        print(f"Text Output Shape: {txt_out.shape}")
        print("-> Test MPS thành công!")
    except Exception as e:
        print(f"-> Vẫn lỗi: {e}")