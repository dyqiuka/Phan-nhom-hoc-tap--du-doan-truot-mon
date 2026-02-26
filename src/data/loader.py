import pandas as pd
import yaml
import os

def get_project_root():
    """
    [Bí quyết MLOps] Tự động dò tìm thư mục gốc của dự án.
    Cho dù bạn chạy code từ Jupyter (notebooks/) hay Terminal (root), 
    nó luôn xác định đúng tọa độ của file config và data.
    """
    # Lấy đường dẫn tuyệt đối của thư mục chứa file loader.py hiện tại (src/data/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Lùi lại 2 cấp thư mục (từ src/data -> src -> gốc dự án)
    return os.path.abspath(os.path.join(current_dir, "../../"))

def load_config(config_name="configs/params.yaml"):
    """Đọc file cấu hình một cách an toàn và động (Dynamic path)"""
    root_dir = get_project_root()
    config_path = os.path.join(root_dir, config_name)
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"[LỖI] Không tìm thấy file cấu hình tại: {config_path}")
        
    with open(config_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

def load_and_merge_data():
    """
    Tải dữ liệu thô (Toán & BĐN) và tự động gộp (merge) lại 
    dựa trên các thuộc tính khóa lấy từ params.yaml.
    """
    config = load_config()
    root_dir = get_project_root()
    
    # Lấy đường dẫn từ file config (Đã sửa khớp với params.yaml mới)
    path_mat = os.path.join(root_dir, config['paths']['raw_mat'])
    path_por = os.path.join(root_dir, config['paths']['raw_por'])
    
    if not os.path.exists(path_mat) or not os.path.exists(path_por):
        raise FileNotFoundError(f"[LỖI] Thiếu file CSV trong thư mục: {os.path.join(root_dir, 'data/raw/')}")
        
    print(f"-> Đang tải dữ liệu Toán (sep=';')...")
    df_mat = pd.read_csv(path_mat, sep=';')
    
    print(f"-> Đang tải dữ liệu Bồ Đào Nha (sep=';')...")
    df_por = pd.read_csv(path_por, sep=';')
    
    # Đọc mảng 13 thuộc tính khóa từ config
    merge_keys = config['data_prep']['merge_keys']
    print(f"-> Đang gộp dữ liệu theo {len(merge_keys)} thuộc tính khóa...")
    
    # Nối dữ liệu (Inner join)
    df_merged = pd.merge(df_mat, df_por, on=merge_keys, how='inner', suffixes=('_mat', '_por'))
    
    print(f"-> Gộp thành công! Tổng số sinh viên học cả 2 môn: {len(df_merged)}")
    
    return df_merged