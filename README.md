# 🎓 HỆ THỐNG PHÂN NHÓM HỌC TẬP VÀ DỰ ĐOÁN TRƯỢT MÔN
*(Educational Data Mining: Student Performance Analysis & Early Warning System)*

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost%20%7C%20KMeans%20%7C%20Apriori-orange)
![Data Mining](https://img.shields.io/badge/Process-CRISP--DM-success)
![University](https://img.shields.io/badge/University-Đại_học_Đại_Nam-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## 📑 MỤC LỤC
1. [Giới thiệu dự án](#1-giới-thiệu-dự-án)
2. [Nhóm thực hiện](#2-nhóm-thực-hiện)
3. [Đặc tả bộ dữ liệu (Data Dictionary)](#3-đặc-tả-bộ-dữ-liệu-data-dictionary)
4. [Kiến trúc hệ thống và Quy trình CRISP-DM](#4-kiến-trúc-hệ-thống-và-quy-trình-crisp-dm)
5. [Cấu trúc mã nguồn (Repository Structure)](#5-cấu-trúc-mã-nguồn-repository-structure)
6. [Phương pháp luận và Thuật toán](#6-phương-pháp-luận-và-thuật-toán)
7. [Kết quả thực nghiệm](#7-kết-quả-thực-nghiệm)
8. [Phân tích lỗi chuyên sâu (Error Analysis)](#8-phân-tích-lỗi-chuyên-sâu-error-analysis)
9. [Khuyến nghị quản trị (Actionable Insights)](#9-khuyến-nghị-quản-trị-actionable-insights)
10. [Hướng dẫn Cài đặt & Sử dụng](#10-hướng-dẫn-cài-đặt--sử-dụng)

---

## 1. GIỚI THIỆU DỰ ÁN
[cite_start]Đây là Đồ án Bài tập lớn môn học **Dữ liệu lớn, Khai phá dữ liệu** (Đề tài 15) của sinh viên ngành Công nghệ thông tin, Trường Đại học Đại Nam[cite: 1, 4]. 

[cite_start]Nghiên cứu này trình bày việc ứng dụng quy trình Khai phá dữ liệu (CRISP-DM) nhằm xây dựng hệ thống cảnh báo sớm nguy cơ trượt môn của sinh viên[cite: 23]. [cite_start]Thay vì đánh giá năng lực dựa hoàn toàn vào điểm thi cuối kỳ - một phương pháp mang tính "phản ứng chậm" (Reactive), hệ thống này hướng tới cơ chế "hành động phủ đầu" (Proactive) để phát hiện nhóm sinh viên rủi ro trước khi kỳ thi diễn ra[cite: 51, 52, 53, 54].

Hệ thống giải quyết 4 bài toán cốt lõi:
* [cite_start]**Khai phá luật kết hợp (Apriori):** Nhận diện các khuôn mẫu hành vi rủi ro[cite: 24].
* [cite_start]**Phân cụm (K-Means):** Phân cực sinh viên thành các nhóm đặc trưng để can thiệp cá nhân hóa[cite: 24, 60].
* [cite_start]**Phân lớp (XGBoost) & Học bán giám sát (Self-Training):** Đột phá giải quyết bài toán "thiếu nhãn" ở đầu học kỳ[cite: 25, 26, 63, 64].
* [cite_start]**Dự báo chuỗi thời gian (ETS):** Ngoại suy xu hướng điểm số cuối kỳ từ đà tiến bộ[cite: 26, 66].

---

## 2. NHÓM THỰC HIỆN
* [cite_start]**Bùi Khương Duy** (Sinh viên thực hiện) [cite: 8]
* [cite_start]**Đào Anh Dũng** (Sinh viên thực hiện) [cite: 8]
* [cite_start]**Trần Hiếu Nghĩa** (Sinh viên thực hiện) [cite: 8]
* **Giảng viên hướng dẫn:** ThS. [cite_start]Lê Thị Thùy Trang (Khoa Công nghệ Thông tin) [cite: 10, 14]

---

## 3. ĐẶC TẢ BỘ DỮ LIỆU (DATA DICTIONARY)
[cite_start]Hệ thống sử dụng bộ dữ liệu chuẩn mực **UCI Student Performance Dataset** phản ánh thành tích tại hai trường trung học ở Bồ Đào Nha đối với môn Toán và tiếng Bồ Đào Nha[cite: 86, 87].

### Thống kê sau tiền xử lý:
* [cite_start]**Hợp nhất dữ liệu (Merged Data):** Sử dụng thuật toán `Inner Join` qua 13 thuộc tính khóa định danh (như `school, sex, age, address, famsize...`), thu được chính xác **382 sinh viên** học song song cả hai môn, loại bỏ hoàn toàn trùng lặp[cite: 89, 90, 315].
* [cite_start]**Không gian đặc trưng (Feature Space):** 53 thuộc tính gốc (24 biến phân loại, 29 biến số học), mở rộng lên 59 thuộc tính sau bước Rời rạc hóa (Binning)[cite: 91, 92, 93, 96].
* [cite_start]**Toàn vẹn dữ liệu:** Tỷ lệ Missing Values là **0%**[cite: 97].
* [cite_start]**Phân phối nhãn (Target Imbalance):** Biến mục tiêu `is_pass` ($G3 \ge 10$) thể hiện sự mất cân bằng với **66.8% Đỗ** và **33.2% Trượt**[cite: 104, 156, 157].

---

## 4. KIẾN TRÚC HỆ THỐNG VÀ QUY TRÌNH CRISP-DM
[cite_start]Dự án được triển khai thành một Data Pipeline hoàn chỉnh gồm 6 bước chuẩn CRISP-DM[cite: 311, 312]:
1.  [cite_start]**Nạp & Hợp nhất:** Gộp dữ liệu môn Toán và Bồ Đào Nha[cite: 323].
2.  [cite_start]**Tiền xử lý, Rời rạc hóa & Chống Leakage:** Xóa bỏ hoàn toàn cột điểm `G3` ở không gian đặc trưng đầu vào để ngăn chặn rủi ro "rò rỉ dữ liệu" (Data Leakage) khi dự đoán nhãn[cite: 317, 319, 320, 324].
3.  [cite_start]**Khai phá K-Means & Apriori**[cite: 325].
4.  [cite_start]**Phân lớp:** Huấn luyện Baseline vs XGBoost vs Self-Training[cite: 326].
5.  [cite_start]**Dự báo chuỗi thời gian điểm số (ETS)**[cite: 327].
6.  [cite_start]**Đánh giá (PR-AUC, F1-Score) & Rút ra Insight**[cite: 328].

---

## 5. CẤU TRÚC MÃ NGUỒN (REPOSITORY STRUCTURE)
[cite_start]Tuân thủ nguyên lý kỹ nghệ phần mềm và lập trình hướng đối tượng (OOP), logic hệ thống được tách bạch hoàn toàn với giao diện báo cáo[cite: 383, 384].

```text
STUDENT_PERFORMANCE_ANALYSIS/
├── configs/
│   └── params.yaml           # Quản lý cấu hình: seed, paths, threshold_pass
├── data/                     # Thư mục chứa dữ liệu raw/ và processed/
├── notebooks/                # Các file Jupyter Notebook trình bày báo cáo (01 -> 06)
├── outputs/                  # Lưu trữ figures/, metrics/ và models/
├── scripts/
│   └── run_pipeline.py       # Tự động hóa toàn bộ luồng pipeline
└── src/                      # Toàn bộ logic lõi của dự án (OOP)
    ├── data/
    │   ├── loader.py         # Logic merge 2 dataset Toán và Bồ Đào Nha
    │   └── cleaner.py        # Chuẩn hóa điểm, xử lý Missing Values / Outliers
    ├── features/
    │   └── builder.py        # Binning biến liên tục và tạo nhãn Pass/Fail
    ├── mining/
    │   ├── association.py    # Logic khai phá luật kết hợp (Apriori)
    │   └── clustering.py     # Logic phân cụm sinh viên (K-Means)
    ├── models/
    │   ├── supervised.py     # Huấn luyện XGBoost, Logistic Regression, Decision Tree
    │   ├── semi_supervised.py# Thuật toán Self-Training (Label Spreading)
    │   └── advanced_time_series.py # Lõi dự báo ETS và Naive Baseline
    └── evaluation/
        ├── metrics.py        # Tính toán F1-score, PR-AUC, sMAPE
        └── plots.py          # Vẽ Confusion Matrix, Learning Curve