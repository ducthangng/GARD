import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossModalFusion(nn.Module):
    def __init__(self, visual_dim=2048, text_dim=768, fusion_dim=512):
        super(CrossModalFusion, self).__init__()
        
        # 1. Project cả 2 về cùng một không gian chiều (Common Space)
        # Lý do: Không thể cộng vector 2048 với vector 768 được.
        self.visual_projector = nn.Sequential(
            nn.Linear(visual_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU()
        )
        
        self.text_projector = nn.Sequential(
            nn.Linear(text_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU()
        )
        
        # 2. Attention Gate (Cơ chế "Trọng số")
        # Mạng này học một giá trị alpha (0 -> 1)
        # Nếu alpha cao -> Tin vào Ảnh. Nếu thấp -> Tin vào Text.
        self.attention_gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Tanh(),
            nn.Linear(fusion_dim, 1),
            nn.Sigmoid() # Output bắt buộc từ 0 đến 1
        )
        
        # 3. Final processing
        self.output_layer = nn.LayerNorm(fusion_dim)

    def forward(self, visual_emb, text_emb):
        """
        Input:
            visual_emb: [Batch, 2048]
            text_emb:   [Batch, 768]
        Output:
            fused_emb:  [Batch, 512]
            attention_score: [Batch, 1] (Để vẽ biểu đồ giải thích sau này)
        """
        # B1: Chiếu về cùng kích thước [Batch, 512]
        v_proj = self.visual_projector(visual_emb)
        t_proj = self.text_projector(text_emb)
        
        # B2: Tính Attention Score
        # Nối 2 vector lại để mạng quyết định
        combined = torch.cat([v_proj, t_proj], dim=1) # [Batch, 1024]
        alpha = self.attention_gate(combined)         # [Batch, 1] (Giá trị trọng số của Ảnh)
        
        # B3: Fusion (Trộn)
        # Công thức: Result = (alpha * Ảnh) + ((1 - alpha) * Text)
        # Đây là điểm "Novelty": Không phải cộng đều, mà cộng có trọng số.
        fused_emb = (alpha * v_proj) + ((1 - alpha) * t_proj)
        
        # B4: Normalize
        fused_emb = self.output_layer(fused_emb)
        
        return fused_emb, alpha

# --- UNIT TEST ---
if __name__ == "__main__":
    print("\n--- Testing Cross-Modal Fusion ---")
    
    # Giả lập dữ liệu đầu ra từ Task 4
    batch_size = 4
    dummy_visual = torch.randn(batch_size, 2048)
    dummy_text = torch.randn(batch_size, 768)
    
    # Khởi tạo model
    fusion_model = CrossModalFusion()
    
    # Chạy thử
    fused_output, attn_weights = fusion_model(dummy_visual, dummy_text)
    
    print(f"Input Visual: {dummy_visual.shape}")
    print(f"Input Text:   {dummy_text.shape}")
    print("-" * 30)
    print(f"Fused Output: {fused_output.shape}")   # Mong đợi: [4, 512]
    print(f"Attn Weights: {attn_weights.shape}")  # Mong đợi: [4, 1]
    
    print("\nSample Attention Scores (Độ tin cậy vào ảnh):")
    print(attn_weights.detach().numpy().flatten())