import pandas as pd
import numpy as np

def clean_data(df):
    """
    [Lõi MLOps] Pipeline làm sạch và chuẩn hóa dữ liệu:
    1. Xóa dòng trùng lặp (Duplicates).
    2. Chuẩn hóa chuỗi ký tự (loại bỏ khoảng trắng thừa, đưa về chữ thường).
    3. Kiểm soát biên độ điểm số (G1, G2, G3) chuẩn thang 0-20.
    4. Vá lỗi khuyết thiếu (Missing values) bằng Median (số) và Mode (chữ).
    """
    print("-> [Cleaner] Đang khởi động máy giặt dữ liệu...")
    df_clean = df.copy() # Bọc copy() để tránh lỗi SettingWithCopyWarning kinh điển
    initial_shape = df_clean.shape

    # -----------------------------------------
    # 1. DỌN DẸP DÒNG TRÙNG LẶP (DUPLICATES)
    # -----------------------------------------
    df_clean = df_clean.drop_duplicates()
    dropped_rows = initial_shape[0] - df_clean.shape[0]
    if dropped_rows > 0:
        print(f"   [+] Đã dọn dẹp {dropped_rows} dòng dữ liệu trùng lặp (Spam/Clone).")
    else:
        print("   [+] Không phát hiện dòng trùng lặp.")

    # -----------------------------------------
    # 2. CHUẨN HÓA KIỂU CHỮ (TEXT STANDARDIZATION)
    # -----------------------------------------
    # Cực kỳ quan trọng để lát nữa chạy Apriori không bị lỗi ' yes' khác 'yes'
    cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        # Xóa khoảng trắng 2 đầu và đưa về chữ thường (lowercase)
        df_clean[col] = df_clean[col].astype(str).str.strip().str.lower()
    print(f"   [+] Đã chuẩn hóa văn bản (strip & lowercase) cho {len(cat_cols)} biến phân loại.")

    # -----------------------------------------
    # 3. KIỂM SOÁT BIÊN ĐỘ ĐIỂM SỐ (OUTLIER CLIPPING)
    # -----------------------------------------
    # Hệ thống điểm Bồ Đào Nha chỉ cho phép từ 0 đến 20. Nếu ai nhập nhầm 25 thì ép về 20.
    grade_cols = [col for col in df_clean.columns if col.startswith(('G1', 'G2', 'G3'))]
    for col in grade_cols:
        # Ép khung giá trị [0, 20]
        df_clean[col] = df_clean[col].clip(lower=0, upper=20)
    if grade_cols:
        print(f"   [+] Đã chuẩn hóa thang điểm 0-20 cho các cột: {', '.join(grade_cols)}.")

    # -----------------------------------------
    # 4. VÁ LỖI KHUYẾT THIẾU (MISSING VALUES IMPUTATION)
    # -----------------------------------------
    total_missing = df_clean.isnull().sum().sum()
    if total_missing > 0:
        print(f"   [+] Phát hiện {total_missing} ô trống, đang tự động vá (Imputation)...")
        
        # Biến số học (Numeric): Điền bằng Trung vị (Median) để chống nhiễu
        num_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                
        # Biến phân loại (Categorical): Điền bằng giá trị xuất hiện nhiều nhất (Mode)
        for col in cat_cols:
            if df_clean[col].isnull().any():
                mode_val = df_clean[col].mode()[0]
                df_clean[col] = df_clean[col].fillna(mode_val)
                
        print("   [+] Đã vá xong toàn bộ dữ liệu khuyết thiếu.")
    else:
        print("   [+] Dữ liệu không chứa ô trống (No Missing Values).")

    print(f"-> [Cleaner] Hoàn tất! Kích thước dữ liệu sạch: {df_clean.shape}")
    return df_clean