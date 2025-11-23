import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# Import kiến trúc model (đảm bảo code trong train.py và encoders.py khớp nhau)
from train import MMKG_EndToEnd
from encoders import VisualEncoder, TextEncoder # Cần import để load state_dict

# --- CẤU HÌNH ---
MODEL_PATH = "./dataset/mmkg_model_v1.pth"
DEVICE = torch.device("cpu")
CLASSES = ["Tomato Early Blight", "Tomato Late Blight", "Tomato Healthy"] # Sửa lại cho đúng thứ tự LabelEncoder của bạn

def predict_one_case(image_path, text_description):
    print(f"\n--- Analyzing Case: {image_path} ---")
    
    # 1. Prepare Model
    # Lưu ý: num_classes phải khớp với lúc train (3 classes)
    model = MMKG_EndToEnd(num_classes=len(CLASSES)) 
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() # Chuyển sang chế độ đánh giá (không dropout)
    
    # 2. Process Input
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(DEVICE) # [1, 3, 224, 224]
        
        # Text input
        texts = [text_description]
        
        # 3. Forward Pass (Hack vào forward để lấy Attention Weight)
        with torch.no_grad():
            # Gọi các module lẻ để lấy giá trị trung gian
            v_emb = model.vis_enc(img_tensor)
            t_emb = model.txt_enc(texts)
            
            # Gọi Fusion để lấy Attention Score (Cái này quan trọng cho Paper!)
            fused_emb, attn_weights = model.fusion(v_emb, t_emb)
            
            # Tạo dummy edge cho 1 node (self-loop) để chạy qua GNN
            dummy_edge = torch.tensor([[0], [0]], dtype=torch.long).to(DEVICE)
            logits, _ = model.gnn(fused_emb, dummy_edge)
            
            probs = torch.nn.functional.softmax(logits, dim=1)
            
    except Exception as e:
        print(f"Error: {e}")
        return

    # 4. Visualization Result
    conf, pred_idx = torch.max(probs, 1)
    pred_label = CLASSES[min(pred_idx.item(), len(CLASSES)-1)]
    attn_score = attn_weights.item() # 0 -> 1
    
    print(f"✅ Prediction: {pred_label} (Confidence: {conf.item():.2%})")
    print(f"🧠 Reasoning Attention Score: {attn_score:.4f}")
    
    if attn_score > 0.5:
        print("=> Model quyết định tin vào HÌNH ẢNH nhiều hơn.")
    else:
        print("=> Model quyết định tin vào VĂN BẢN mô tả nhiều hơn.")
        
    # Vẽ hình minh họa (Optional)
    plt.imshow(img)
    plt.title(f"Pred: {pred_label} | Visual Trust: {attn_score:.2f}")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    # --- TEST CASE ---
    # Bạn hãy trỏ đường dẫn đến 1 file ảnh thật trong máy bạn
    test_img = "./dataset/raw_images/Tomato___Early_blight/1723454500377.jpg" 
    # Mô tả giả lập
    test_text = "Leaves have concentric rings and dark spots."
    
    # Nếu chưa có ảnh, code sẽ báo lỗi, hãy đổi đường dẫn cho đúng
    import os
    if os.path.exists("./dataset/raw_images"):
        # Lấy đại 1 ảnh đầu tiên tìm thấy để test
        for root, dirs, files in os.walk("./dataset/raw_images"):
            for file in files:
                if file.endswith("JPG"):
                    test_img = os.path.join(root, file)
                    break
            break
    
    predict_one_case(test_img, test_text)