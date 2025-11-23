import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights
from PIL import Image
import os
import glob
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# --- CẤU HÌNH ---
# Chạy Vision Only nên ta có thể dùng Batch Size lớn hơn
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_DIR = "/content/dataset" # Đảm bảo bạn đã unzip dataset ở đây

print(f"🔥 STARTING VISION PRE-TRAINING ON {DEVICE}")

# --- 1. DATASET RIÊNG CHO VISION (Nhẹ hơn, không cần Graph) ---
class VisionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.data = []
        self.labels = []
        
        # Quét toàn bộ ảnh trong folder raw_images
        # Cấu trúc: raw_images/Tên_Bệnh/ảnh.jpg
        search_path = os.path.join(root_dir, "raw_images", "*", "*")
        image_files = glob.glob(search_path)
        
        valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
        
        print("Scanning images...")
        for img_path in image_files:
            if img_path.endswith(valid_extensions):
                # Lấy tên folder làm nhãn (VD: Tomato___Early_blight)
                label = os.path.basename(os.path.dirname(img_path))
                self.data.append(img_path)
                self.labels.append(label)
                
        # Mã hóa nhãn
        self.le = LabelEncoder()
        self.encoded_labels = self.le.fit_transform(self.labels)
        self.classes = self.le.classes_
        
        print(f"✅ Found {len(self.data)} images.")
        print(f"📊 Classes ({len(self.classes)}): {self.classes}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.encoded_labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            return torch.zeros(3, 224, 224), torch.tensor(0)

# --- 2. MODEL CHUYÊN BIỆT (ResNet50 + Classifier) ---
class PlantDiseaseClassifier(nn.Module):
    def __init__(self, num_classes):
        super(PlantDiseaseClassifier, self).__init__()
        # Load ImageNet Weights
        weights = ResNet50_Weights.IMAGENET1K_V1
        self.backbone = models.resnet50(weights=weights)
        
        # Thay thế lớp Fully Connected cuối cùng
        # ResNet gốc output 1000 class -> sửa thành num_classes của mình
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

# --- 3. TRAINING LOOP ---
def run_pretraining():
    # Augmentation mạnh tay để model học tốt
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = VisionDataset(DATASET_DIR, transform=train_transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    # Tính Class Weights (quan trọng nếu dữ liệu lệch)
    class_weights = compute_class_weight('balanced', classes=np.unique(dataset.encoded_labels), y=dataset.encoded_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    
    model = PlantDiseaseClassifier(len(dataset.classes)).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    print("\n🚀 STARTING VISION PRE-TRAINING...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        
        print(f"Ep [{epoch+1}/{EPOCHS}] Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}% | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        scheduler.step(epoch_loss)
        
    # --- QUAN TRỌNG: LƯU LẠI BACKBONE ---
    # Ta chỉ cần lưu phần "Backbone" (trừ lớp FC cuối) để sau này nạp vào MMKG
    torch.save(model.state_dict(), "resnet_plant_expert.pth")
    print("\n✅ Saved full model to 'resnet_plant_expert.pth'")

if __name__ == "__main__":
    run_pretraining()