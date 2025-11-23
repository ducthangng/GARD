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
from sklearn.utils.class_weight import compute_class_weight

# --- IMPORT LOCAL MODULES ---
# Ensure encoders.py, fusion.py, gnn.py are in the same folder
from encoders import VisualEncoder, TextEncoder
from fusion import CrossModalFusion
from gnn import GraphReasoningModel

# --- CONFIGURATION ---
# Auto-detect GPU (Crucial for Colab)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters for Fine-tuning
BATCH_SIZE = 16         # 16 is optimal for T4 GPU to smooth out gradients
EPOCHS = 30             # 30 epochs is sufficient for 4000+ images
IMG_LIMIT = None        # None = Use ALL data

print(f"🚀 STARTING FINE-TUNING MODE ON {DEVICE}")
print(f"Hyperparams: BS={BATCH_SIZE}, Epochs={EPOCHS}")

# --- 1. DATASET CLASS ---
class MMKGDatasetV2(Dataset):
    def __init__(self, graph_path, transform=None, limit=None):
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"Graph file not found at {graph_path}. Run build_graph.py first!")

        with open(graph_path, 'rb') as f:
            self.G = pickle.load(f)
        
        self.transform = transform
        self.data_list = []
        self.labels = []
        
        print("Scanning Graph for data...")
        for node_id, attr in self.G.nodes(data=True):
            if attr.get('type') == 'Disease':
                label = attr.get('name')
                desc = attr.get('description', "No description")
                img_paths = attr.get('image_paths', [])
                
                # Apply limit if set
                current_imgs = img_paths[:limit] if limit else img_paths
                
                for img_path in current_imgs:
                    if os.path.exists(img_path):
                         self.data_list.append({
                            'img_path': img_path,
                            'text': desc,
                            'label_name': label
                        })
                         self.labels.append(label)
        
        # Encode Labels (String -> Int)
        self.le = LabelEncoder()
        self.encoded_labels = self.le.fit_transform(self.labels)
        print(f"-> Dataset ready: {len(self.data_list)} samples across {len(self.le.classes_)} classes.")
        print(f"-> Classes: {self.le.classes_}")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        try:
            # Load Image
            image = Image.open(item['img_path']).convert('RGB')
            if self.transform:
                image = self.transform(image)
            
            # Load Text & Label
            text = item['text']
            label = torch.tensor(self.encoded_labels[idx], dtype=torch.long)
            
            return image, text, label
        except Exception as e:
            # Robust error handling
            # print(f"Error loading {item['img_path']}: {e}")
            return torch.zeros(3, 224, 224), "Error", torch.tensor(0)

# --- 2. MODEL CLASS (UPDATED) ---
class MMKG_EndToEnd_V2(nn.Module):
    def __init__(self, num_classes):
        super(MMKG_EndToEnd_V2, self).__init__()
        
        # Path to the Vision model you pretrained (ensure this file exists!)
        PRETRAINED_PATH = "./resnet_plant_expert.pth" 
        
        print(f"🚀 Initializing MMKG. Looking for Plant Expert weights at: {PRETRAINED_PATH}")
        
        # Initialize Encoders (Unfrozen for fine-tuning)
        # NOTE: Your encoders.py VisualEncoder must accept 'pretrained_path'
        self.vis_enc = VisualEncoder(pretrained_path=PRETRAINED_PATH, freeze_layers=False)
        self.txt_enc = TextEncoder(freeze_layers=False)
        
        # Fusion & GNN
        self.fusion = CrossModalFusion()
        self.gnn = GraphReasoningModel(input_dim=512, output_dim=num_classes)

    def forward(self, images, texts):
        # --- STRATEGY: TEXT DROPOUT ---
        # During training, 50% of the time, replace text with empty strings.
        # This forces the model to rely on the Visual Encoder.
        if self.training and torch.rand(1).item() > 0.5: 
             texts = [""] * len(texts)

        # 1. Encode
        v_emb = self.vis_enc(images)
        t_emb = self.txt_enc(texts)
        
        # 2. Fuse
        fused_emb, attn_weights = self.fusion(v_emb, t_emb)
        
        # 3. Dynamic Edges (Self-loops for batch processing)
        curr_bs = fused_emb.size(0)
        dynamic_edges = torch.arange(curr_bs, device=fused_emb.device).repeat(2, 1)
        
        # 4. Reason
        logits, _ = self.gnn(fused_emb, dynamic_edges)
        
        return logits

# --- 3. TRAINING LOOP ---
def train_v2():
    # Strong Augmentation to prevent Overfitting
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Initialize Dataset
    # Ensure 'graph_data.gpickle' was rebuilt with FULL DATA using build_graph.py
    graph_file = "./dataset/graph_data.gpickle"
    if not os.path.exists(graph_file):
        # Fallback for Colab default path
        graph_file = "/content/dataset/graph_data.gpickle"
        
    dataset = MMKGDatasetV2(graph_file, transform=train_transform, limit=IMG_LIMIT)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    # Calculate Class Weights (Handle imbalance)
    class_weights = compute_class_weight('balanced', classes=np.unique(dataset.encoded_labels), y=dataset.encoded_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    print(f"⚖️ Class Weights: {class_weights}")

    # Initialize Model
    model = MMKG_EndToEnd_V2(num_classes=len(dataset.le.classes_)).to(DEVICE)
    
    # --- DIFFERENTIAL LEARNING RATES ---
    optimizer = optim.AdamW([
        # Backbone (ResNet/BERT): Learn slowly to preserve pre-trained knowledge
        {'params': model.vis_enc.parameters(), 'lr': 1e-5}, 
        {'params': model.txt_enc.parameters(), 'lr': 1e-5},
        
        # Heads (Fusion/GNN): Learn fast to adapt to new task
        {'params': model.fusion.parameters(), 'lr': 2e-4},  
        {'params': model.gnn.parameters(), 'lr': 2e-4}
    ], weight_decay=1e-4)
    
    # Scheduler (Removed 'verbose=True' to fix PyTorch error)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    print("\n🔥 STARTING TRAINING LOOP...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for i, (imgs, texts, labels) in enumerate(dataloader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward
            outputs = model(imgs, texts)
            loss = criterion(outputs, labels)
            
            # Backward
            loss.backward()
            
            # Gradient Clipping (Prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
            # Calculate Batch Accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if i % 50 == 0:
                print(f"Ep[{epoch+1}/{EPOCHS}] Step[{i}] Loss:{loss.item():.4f} Acc:{(correct/total)*100:.1f}%")
        
        # Epoch Summary
        avg_loss = total_loss / len(dataloader)
        epoch_acc = (correct / total) * 100
        
        print(f"==> Epoch {epoch+1} Summary: Loss={avg_loss:.4f} | Accuracy={epoch_acc:.2f}%")
        
        # Update LR
        scheduler.step(avg_loss)
        
        # Save Checkpoint every 5 epochs
        if (epoch+1) % 5 == 0:
            torch.save(model.state_dict(), f"./dataset/mmkg_model_v2_ep{epoch+1}.pth")

    # Save Final Model
    torch.save(model.state_dict(), "./dataset/mmkg_model_v2_final.pth")
    print("\n✅ Fine-tuning Complete! Model saved to ./dataset/mmkg_model_v2_final.pth")

if __name__ == "__main__":
    train_v2()