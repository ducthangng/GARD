import json
import os
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt

# --- CẤU HÌNH ĐƯỜNG DẪN ---
DATASET_DIR = "./dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "raw_images")
JSON_PATH = os.path.join(DATASET_DIR, "knowledge_data", "disease_info.json")
OUTPUT_GRAPH_PATH = "./dataset/graph_data.gpickle" # File save graph để dùng sau này

def build_knowledge_graph():
    # 1. Khởi tạo đồ thị có hướng
    G = nx.DiGraph()
    
    # 2. Load dữ liệu
    print(f"Loading knowledge from {JSON_PATH}...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        disease_data_list = json.load(f)

    # 3. Duyệt qua từng bệnh
    for item in disease_data_list:
        # --- FIX: Lấy dữ liệu từ trong key 'info' ---
        info_data = item['info']  # <--- Bước quan trọng để vào lớp trong
        
        # Các thông tin ID/Folder nằm ở lớp ngoài
        folder_name = item['folder_name']
        disease_id = item['disease_id']
        
        # Các thông tin chi tiết nằm trong lớp 'info'
        disease_detail = info_data['disease']
        
        # --- Xử lý Node Disease ---
        # Tự động quét ảnh
        disease_img_dir = os.path.join(IMAGES_DIR, folder_name)
        image_paths = []
        if os.path.exists(disease_img_dir):
            image_paths = [os.path.join(disease_img_dir, img) 
                           for img in os.listdir(disease_img_dir) 
                           if img.endswith(('.jpg', '.png', '.jpeg'))]
        
        G.add_node(disease_id, 
                   type="Disease",
                   name=disease_detail['name'],
                   description=disease_detail['description_text'],
                   image_paths=image_paths[:50])
        
        print(f"-> Added Disease: {disease_detail['name']} with {len(image_paths)} images")

        # --- Xử lý Symptoms (Lấy từ info_data) ---
        for sym in info_data.get('symptoms', []):
            # Tạo ID duy nhất cho triệu chứng để tránh trùng lặp giữa các bệnh
            # (Dùng hash hoặc slug name)
            sym_slug = sym['name'].replace(' ', '_').upper()
            sym_id = f"SYM_{sym_slug}"
            
            if not G.has_node(sym_id):
                G.add_node(sym_id, 
                           type="Symptom",
                           name=sym['name'],
                           visual_desc=sym['visual_description'])
            
            G.add_edge(disease_id, sym_id, relation="CAUSES")

        # --- Xử lý Environment (Lấy từ info_data) ---
        env = info_data.get('environment')
        if env:
            env_slug = env['condition'].split(' ')[0].upper() # Lấy từ đầu làm ID cho ngắn
            env_id = f"ENV_{env_slug}"
            if not G.has_node(env_id):
                G.add_node(env_id, type="Environment", condition=env['condition'])
            
            G.add_edge(disease_id, env_id, relation="THRIVES_IN", value=env.get('value_range'))

        # --- Xử lý Control Methods (Lấy từ info_data) ---
        for ctrl in info_data.get('control_methods', []):
            ctrl_slug = ctrl['name'].replace(' ', '_').upper()
            ctrl_id = f"CTRL_{ctrl_slug}"
            if not G.has_node(ctrl_id):
                G.add_node(ctrl_id, type="ControlMethod", name=ctrl['name'], method_type=ctrl['type'])
            
            G.add_edge(ctrl_id, disease_id, relation="TREATS", instruction=ctrl.get('instruction'))

    return G

def print_graph_stats(G):
    print("\n--- GRAPH STATISTICS ---")
    print(f"Total Nodes: {G.number_of_nodes()}")
    print(f"Total Edges: {G.number_of_edges()}")
    
    # Đếm số lượng node theo loại
    node_types = {}
    for n, attr in G.nodes(data=True):
        t = attr.get('type', 'Unknown')
        node_types[t] = node_types.get(t, 0) + 1
    
    print("Nodes breakdown:", node_types)
    
    # Check thử 1 node bệnh xem có ảnh chưa
    sample_disease = [n for n, attr in G.nodes(data=True) if attr.get('type') == "Disease"][0]
    print(f"\nSample Verification Node '{sample_disease}':")
    print(f"- Image count mapped: {len(G.nodes[sample_disease]['image_paths'])}")
    print(f"- Neighbors: {list(G.neighbors(sample_disease))}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    my_graph = build_knowledge_graph()
    print_graph_stats(my_graph)
    
    # Lưu graph xuống đĩa để Task sau dùng tiếp
    import pickle
    with open(OUTPUT_GRAPH_PATH, 'wb') as f:
        pickle.dump(my_graph, f)
    print(f"\nGraph saved to {OUTPUT_GRAPH_PATH}")