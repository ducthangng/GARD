import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pickle
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Import các module bạn đã viết
from encoders import VisualEncoder, TextEncoder
from fusion import CrossModalFusion
from gnn import GraphReasoningModel

# --- CẤU HÌNH ---
BATCH_SIZE = 4  # Để nhỏ vì chạy trên máy cá nhân (Mac)
LEARNING_RATE = 1e-4
EPOCHS = 5
# DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu") # Tận dụng GPU M1/M2/M3
DEVICE = torch.device("cpu")
print(f"-> Training on device: {DEVICE}")

# --- 1. DATASET CLASS ---
class MMKGDataset(Dataset):
    def __init__(self, graph_path, transform=None):
        # Load Graph đã dựng ở Task 3
        with open(graph_path, 'rb') as f:
            self.G = pickle.load(f)
        
        self.transform = transform
        self.data_list = [] # Danh sách (ảnh, text, label)
        self.labels = []
        
        # Duyệt qua graph để lấy dữ liệu training
        print("Preparing dataset from Graph...")
        for node_id, attr in self.G.nodes(data=True):
            if attr.get('type') == 'Disease':
                label = attr.get('name')
                desc = attr.get('description', "No description")
                
                # Lấy danh sách ảnh của bệnh này
                img_paths = attr.get('image_paths', [])
                for img_path in img_paths: # Lấy hết ảnh
                    if os.path.exists(img_path):
                         self.data_list.append({
                            'img_path': img_path,
                            'text': desc,
                            'label_name': label,
                            'node_id': node_id
                        })
                         self.labels.append(label)
        
        # Mã hóa nhãn (VD: "Tomato Late Blight" -> 0)
        self.le = LabelEncoder()
        self.encoded_labels = self.le.fit_transform(self.labels)
        print(f"-> Found {len(self.data_list)} training samples. Classes: {len(self.le.classes_)}")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        # 1. Load & Process Image
        image = Image.open(item['img_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        # 2. Get Text & Label
        text = item['text']
        label = torch.tensor(self.encoded_labels[idx], dtype=torch.long)
        
        return image, text, label

# --- 2. END-TO-END MODEL ---
class MMKG_EndToEnd(nn.Module):
    def __init__(self, num_classes, graph_structure=None):
        super(MMKG_EndToEnd, self).__init__()
        # A. Encoders
        self.vis_enc = VisualEncoder(freeze_layers=True)
        self.txt_enc = TextEncoder(freeze_layers=True)
        
        # B. Fusion
        self.fusion = CrossModalFusion()
        
        # C. GNN (Reasoning)
        self.gnn = GraphReasoningModel(input_dim=512, output_dim=num_classes)

    def forward(self, images, texts):
        # 1. Encode
        v_emb = self.vis_enc(images) # [Batch, 2048]
        t_emb = self.txt_enc(texts)  # [Batch, 768]
        
        # 2. Fuse
        fused_emb, attn_weights = self.fusion(v_emb, t_emb) # [Batch, 512]
        
        # 3. Dynamic Graph Generation (FIX LỖI LAST BATCH)
        # Thay vì dùng graph cố định, ta tạo cạnh nối dựa trên số lượng ảnh thực tế đang có
        current_batch_size = fused_emb.size(0)
        device = fused_emb.device
        
        # Tạo cạnh ngẫu nhiên khớp với batch size hiện tại
        # (Trong thực tế, đây sẽ là bước lấy cạnh từ Knowledge Graph thật)
        dynamic_edges = torch.randint(0, current_batch_size, (2, current_batch_size * 2)).long().to(device)
        
        # 4. Reasoning
        logits, _ = self.gnn(fused_emb, dynamic_edges)
        
        return logits

# --- 3. TRAINING LOOP ---
def train():
    # Setup Data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = MMKGDataset("./dataset/graph_data.gpickle", transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Setup Model (Tạo edge_index giả lập cho batch để code chạy thông suốt bước đầu)
    # Trong thực tế nghiên cứu sâu, ta dùng DGL GraphLoader.
    # dummy_edges = torch.randint(0, BATCH_SIZE, (2, BATCH_SIZE * 2)).to(DEVICE)
    dummy_edges = torch.randint(0, BATCH_SIZE, (2, BATCH_SIZE * 2)).long().to(DEVICE)
    
    model = MMKG_EndToEnd(num_classes=len(dataset.le.classes_), graph_structure=dummy_edges).to(DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    
    print("\n--- START TRAINING ---")
    model.train()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        for i, (imgs, texts, labels) in enumerate(dataloader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            
            # Zero grad
            optimizer.zero_grad()
            
            # Forward
            outputs = model(imgs, texts) # Texts là list string, encoder tự xử lý
            
            # Loss
            loss = criterion(outputs, labels)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if i % 5 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        print(f"==> End of Epoch {epoch+1}, Avg Loss: {total_loss / len(dataloader):.4f}")

    # Save Model
    torch.save(model.state_dict(), "./dataset/mmkg_model_v1.pth")
    print("\nModel saved to ./dataset/mmkg_model_v1.pth")

if __name__ == "__main__":
    train()