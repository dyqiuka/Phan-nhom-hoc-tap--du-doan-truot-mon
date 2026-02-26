import pandas as pd
import numpy as np
import warnings
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Bỏ qua cảnh báo rác của scikit-learn để log in ra sạch đẹp
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def preprocess_for_clustering(df):
    """
    [Lõi MLOps] Tiền xử lý chuyên biệt cho K-Means:
    1. Chỉ lấy các biến số học (Numerical) vì K-Means đo khoảng cách Euclid.
    2. CHỐNG RÒ RỈ DỮ LIỆU (Data Leakage): Bắt buộc phải che đi điểm cuối kỳ (G3_mat) và nhãn (is_pass).
    3. Chuẩn hóa thang đo (Scaling) để biến 'absences' không lấn át biến 'studytime'.
    """
    print("-> [K-Means] Đang chuẩn bị dữ liệu (Lọc số học & Che nhãn dự báo)...")
    
    # 1. Chỉ lấy các cột số học gốc (Bỏ qua các cột Category/Bin vừa tạo ở Bước 2)
    num_df = df.select_dtypes(include=[np.number]).copy()
    
    # 2. Loại bỏ các biến kết quả để máy tính phải "Đoán Mù" dựa trên hành vi
    cols_to_drop = ['G3_mat', 'G3_por', 'is_pass']
    for col in cols_to_drop:
        if col in num_df.columns:
            num_df = num_df.drop(columns=[col])
            
    # Lọc tiếp các cột Bin bị lẫn vào (nếu có)
    num_df = num_df[[c for c in num_df.columns if not c.endswith('_bin')]]
    
    # 3. Chuẩn hóa dữ liệu (Z-score Standardization)
    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(num_df)
    
    # Ép lại thành DataFrame để dễ nhìn
    df_scaled = pd.DataFrame(scaled_matrix, columns=num_df.columns)
    
    print(f"   [+] Dữ liệu đã chuẩn hóa xong. Số lượng đặc trưng đưa vào gom cụm: {df_scaled.shape[1]}")
    return df_scaled, num_df

def find_optimal_k_elbow(df_scaled, max_k=10):
    """
    Tìm K tối ưu bằng phương pháp Khuỷu tay (Elbow Method).
    Thử nghiệm gom từ 1 đến max_k cụm và đo độ biến dạng (Inertia).
    """
    print(f"-> [K-Means] Đang dò tìm số lượng cụm K tối ưu (Từ 1 đến {max_k})...")
    distortions = []
    K_range = range(1, max_k + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        kmeans.fit(df_scaled)
        distortions.append(kmeans.inertia_)
        
    print("   [+] Đã tính xong Inertia cho đường cong Elbow.")
    return distortions, list(K_range)

def apply_kmeans(df_original, df_scaled, k=3):
    """
    Áp dụng K-Means với số cụm K đã chọn để gắn nhãn (Cluster Label) cho từng sinh viên.
    """
    print(f"-> [K-Means] Đang thực thi gom {k} cụm sinh viên...")
    
    # Chạy thuật toán
    kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    clusters = kmeans.fit_predict(df_scaled)
    
    # Gắn nhãn cụm vào dữ liệu gốc để lát nữa phân tích
    df_result = df_original.copy()
    df_result['Cluster'] = clusters
    
    # Đếm số lượng sinh viên mỗi cụm
    cluster_counts = df_result['Cluster'].value_counts().sort_index()
    for cluster_id, count in cluster_counts.items():
        print(f"   [+] Cụm {cluster_id}: {count} sinh viên.")
        
    return df_result, kmeans

def analyze_clusters(df_with_clusters):
    """
    [Vũ khí ăn điểm] Giải thích cụm (Cluster Profiling).
    Tính giá trị trung bình của các hành vi cốt lõi để biết "Cụm 0 là ai? Cụm 1 là ai?".
    """
    print("\n-> [K-Means] TIẾN HÀNH GIẢI MÃ ĐẶC ĐIỂM CÁC CỤM (PROFILING):")
    
    # Chọn ra các cột hành vi/phong độ hay nhất để soi
    key_features = ['studytime_mat', 'absences_mat', 'failures_mat', 'goout', 'freetime', 'G1_mat']
    valid_features = [f for f in key_features if f in df_with_clusters.columns]
    
    if not valid_features:
        return pd.DataFrame()
        
    # Tính trung bình (Mean) các đặc trưng theo từng cụm
    cluster_profile = df_with_clusters.groupby('Cluster')[valid_features].mean().round(2)
    
    return cluster_profile