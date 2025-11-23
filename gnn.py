import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

class GraphReasoningModel(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, output_dim=38, num_heads=2):
        super(GraphReasoningModel, self).__init__()
        
        """
        Args:
            input_dim: 512 (Output của bộ Fusion ở bài trước)
            hidden_dim: 256 (Kích thước vector ẩn)
            output_dim: Số lượng loại bệnh cần phân loại (PlantVillage ~38 bệnh)
            num_heads: Số lượng 'đầu' chú ý (Multi-head Attention)
        """
        
        # 1. GAT Layer 1: Lan truyền thông tin lần 1
        # Input: [Num_Nodes, 512] -> Output: [Num_Nodes, hidden_dim * heads]
        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=0.6)
        
        # 2. GAT Layer 2: Lan truyền thông tin lần 2 (Reasoning sâu hơn)
        # Giúp Node A biết được thông tin của Node C (dù A chỉ nối với B, và B nối C)
        # Input: [Num_Nodes, hidden_dim * heads] -> Output: [Num_Nodes, hidden_dim]
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=0.6)
        
        # 3. Classification Head (Classifier)
        # Từ vector đặc trưng của đồ thị -> Dự đoán ra xác suất bệnh
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index, batch=None):
        """
        x: Ma trận đặc trưng của TẤT CẢ các node [Num_Nodes, 512]
        edge_index: Danh sách các cạnh nối [2, Num_Edges]
        batch: Vector chỉ định node nào thuộc graph nào (dùng khi train theo batch)
        """
        
        # --- BƯỚC 1: SUY LUẬN TRÊN ĐỒ THỊ (Reasoning) ---
        
        # Layer 1: Node lắng nghe hàng xóm
        x = self.gat1(x, edge_index)
        x = F.elu(x) # Activation function
        
        # Layer 2: Tổng hợp thông tin cấp cao
        x = self.gat2(x, edge_index)
        # Lúc này, vector x tại node "Bệnh A" đã chứa cả thông tin của "Triệu chứng" và "Môi trường"
        
        # --- BƯỚC 2: ĐỌC KẾT QUẢ (Readout) ---
        
        # Nếu chúng ta đang train theo Batch (nhiều graph con), cần gộp lại
        if batch is not None:
            # Lấy trung bình cộng các node trong cùng 1 graph để ra vector đại diện Graph
            # (Hoặc có thể chỉ lấy vector của Node Bệnh trung tâm - tùy chiến lược)
            x = global_mean_pool(x, batch)
            
        # --- BƯỚC 3: PHÂN LOẠI ---
        out = self.classifier(x)
        
        return out, x # Trả về cả output và vector feature (để vẽ t-SNE visualization sau này)

# --- UNIT TEST ---
if __name__ == "__main__":
    print("\n--- Testing Graph Reasoning Model (GAT) ---")
    
    # 1. Giả lập dữ liệu Graph
    num_nodes = 10
    feature_dim = 512
    num_classes = 38
    
    # Giả lập đặc trưng node (đầu ra của Fusion)
    dummy_node_features = torch.randn(num_nodes, feature_dim)
    
    # Giả lập các cạnh nối (Edge Index)
    # VD: Node 0 nối Node 1, Node 1 nối Node 2...
    # Format của PyG: 2 dòng, mỗi dòng là list các node index
    dummy_edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4], # Nguồn
        [1, 0, 2, 1, 3, 2, 4, 3]  # Đích
    ], dtype=torch.long)
    
    # 2. Khởi tạo Model
    model = GraphReasoningModel(input_dim=feature_dim, output_dim=num_classes)
    
    # 3. Forward Pass
    logits, embeddings = model(dummy_node_features, dummy_edge_index)
    
    print(f"Input Nodes: {dummy_node_features.shape}")
    print(f"Edges Structure: {dummy_edge_index.shape}")
    print("-" * 30)
    print(f"Logits Output (Score cho 38 bệnh): {logits.shape}") # Mong đợi: [10, 38] (hoặc [1, 38] nếu có pooling)
    print(f"Final Embeddings (Vector tri thức): {embeddings.shape}")
    
    print("\n-> GAT Model initialized successfully. Ready for end-to-end training.")