import papermill as pm
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# 1. Định vị tọa độ thư mục gốc (Chống lỗi sập nguồn đường dẫn)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir if not current_dir.endswith("scripts") else os.path.dirname(current_dir)
os.chdir(project_root) # Ép Terminal chuyển về đúng thư mục gốc

def run_notebooks():
    # 2. [VÁ LỖI CHÍ MẠNG] Sắp xếp lại đúng tuyến tính thời gian
    notebooks = [
        "01_eda.ipynb",
        "02_preprocess_feature.ipynb",
        "03_mining_behavior.ipynb",
        "04_modeling.ipynb",
        "04b_semi_supervised.ipynb",
        "05_time_series_ets.ipynb",   # <-- Phải chạy Time-Series trước để lấy dữ liệu
        "06_evaluation_report.ipynb"  # <-- Báo cáo tổng kết phải là Trùm Cuối!
    ]
    
    input_dir = "notebooks/"
    output_dir = "outputs/reports/"
    os.makedirs(output_dir, exist_ok=True)
        
    print("\n" + "★"*70)
    print("🚀 BẮT ĐẦU CHẠY PIPELINE TỰ ĐỘNG BẰNG PAPERMILL")
    print("★"*70)
    
    for nb in notebooks:
        input_path = os.path.join(input_dir, nb)
        output_path = os.path.join(output_dir, f"out_{nb}") # File chạy xong sẽ có tiền tố out_
        
        if not os.path.exists(input_path):
            print(f"[-] CẢNH BÁO: Bỏ qua - Không tìm thấy file {input_path}")
            continue

        print(f"\n[+] Đang thực thi: {nb}...")
        try:
            # Lệnh "nhạc trưởng" gọi Papermill
            pm.execute_notebook(
                input_path,
                output_path,
                parameters=dict(is_automated=True)
                # Đã gỡ kernel_name để tự động nhận diện môi trường của máy Giảng viên
            )
            print(f"   -> [THÀNH CÔNG] Đã lưu báo cáo tại: {output_path}")
            
        except Exception as e:
            # Bắt lỗi chuẩn MLOps: Sai 1 khâu là dừng toàn bộ dây chuyền
            print(f"   -> [THẤT BẠI] Lỗi nổ máy tại {nb}:\n{e}")
            print("\n" + "!"*70)
            print("🚨 PIPELINE DỪNG KHẨN CẤP DO CÓ LỖI CHÍ MẠNG!")
            print("!"*70)
            sys.exit(1) 
            
    print("\n" + "★"*70)
    print("🎉 CHÚC MỪNG! TOÀN BỘ HỆ THỐNG ĐÃ CHẠY TRƠN TRU 100%!")
    print("★"*70)

if __name__ == "__main__":
    run_notebooks()