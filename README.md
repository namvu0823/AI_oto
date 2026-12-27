# Hợp nhất dữ liệu Camera–LiDAR cho Phát hiện Vật thể 3D (nuScenes)

Bài tập lớn cuối kỳ — **Mã đề 3.1** (*Nhận thức bền vững & đa phương thức*).  
Mục tiêu: So sánh định lượng và định tính 3 hướng tiếp cận trên **`nuScenes v1.0-mini`**:
1. **Camera-only:** `FCOS3D` (pretrained `MMDetection3D`)
2. **LiDAR-only:** `PointPillars` (pretrained `MMDetection3D`)
3. **Camera–LiDAR Fusion:** `Late Fusion` tự cài đặt (**Hungarian + Weighted Boxes Fusion 3D + BEV NMS**)

> **Môi trường khuyến nghị:** Chạy các mô hình trên **Google Colab Free (GPU T4 16 GB)** kết hợp lưu cache trên Google Drive. Máy local chỉ dùng để quản lý mã nguồn, chạy unit test CPU, tổng hợp kết quả và biên soạn báo cáo LaTeX.

---

## Cấu trúc thư mục

```text
AI_oto/
├── debai.pdf                           # Đề bài gốc
├── README.md                           # Tài liệu hướng dẫn chính
├── requirements_local.txt              # Gói nhẹ cho kiểm thử & phân tích local
├── configs/
│   └── experiment_config.yaml          # Cấu hình thống nhất toàn dự án
├── docs/
│   └── huong_dan_sprint_7_ngay.md      # Bảng việc chi tiết từng ngày cho TV1, TV2, TV3
├── notebooks/
│   ├── 01_eda_nuscenes_mini.ipynb      # TV1: Tải, EDA & kiểm tra split overlap
│   ├── 02_setup_mmdet3d_colab.ipynb    # TV2: Cài MMCV/MMDet3D trên Colab Free T4
│   ├── 03_eval_camera_fcos3d.ipynb     # TV1: Inference FCOS3D (gốc + giảm sáng)
│   ├── 04_eval_lidar_pointpillars.ipynb# TV2: Inference PointPillars (gốc + LiDAR 50%)
│   └── 05_late_fusion_and_analysis.ipynb # TV3: Grid search mini_train, eval mini_val & vẽ biểu đồ
├── src/
│   ├── evaluate_utils.py               # Wrapper NuScenesEval, Oracle Check & lọc khoảng cách
│   ├── degradation.py                  # Mô phỏng camera tối 70% & LiDAR thưa 50% (seed=42)
│   ├── benchmark_speed.py              # Đo Latency (ms), FPS, Peak VRAM (GB)
│   ├── late_fusion.py                  # Hungarian + WBF 3D + BEV NMS + I/O JSON nuScenes
│   └── visualize.py                    # Vẽ BEV, chiếu 3D box lên ảnh & ghép video MP4 demo
├── tests/
│   └── test_late_fusion.py             # Unit test CPU cho late_fusion.py
├── results/
│   ├── predictions/                    # JSON dự đoán (lưu trên Drive, tải bản chốt về đây)
│   └── figures/                        # Biểu đồ PDF/PNG 300 DPI cho báo cáo LaTeX
└── report/                             # Khung báo cáo LaTeX (XeLaTeX, Times New Roman 12, giãn dòng 1.2)
    ├── main.tex
    ├── refs.bib
    └── sections/
```

---

## Bắt đầu nhanh

### 1. Chạy unit test local (không cần GPU)
```bash
pip install -r requirements_local.txt
pytest tests/test_late_fusion.py -v
```

### 2. Tổ chức Google Drive dùng chung (Colab Free)
Tạo thư mục `/MyDrive/AI_oto_fusion/` và chia sẻ quyền chỉnh sửa cho cả 3 thành viên:
```text
/MyDrive/AI_oto_fusion/
├── data/nuscenes/          # Giải nén v1.0-mini.tgz tại đây
├── checkpoints/            # File .pth của FCOS3D & PointPillars
├── results/predictions/    # JSON dự đoán dùng chung giữa TV1, TV2, TV3
└── results/figures/        # Biểu đồ PDF/PNG 300 DPI
```

### 3. Thứ tự chạy notebook trên Colab
1. `01_eda_nuscenes_mini.ipynb` (TV1)
2. `02_setup_mmdet3d_colab.ipynb` (TV2 — chốt phiên bản `mmcv`/`mmdet3d` chung)
3. `03_eval_camera_fcos3d.ipynb` (TV1) & `04_eval_lidar_pointpillars.ipynb` (TV2) — chạy song song
4. `05_late_fusion_and_analysis.ipynb` (TV3)

### 4. Bảng kết quả tóm tắt (điền sau Ngày 4–5)

| Mô hình / Kịch bản | mAP ↑ | NDS ↑ | mATE ↓ | mASE ↓ | mAOE ↓ | mAVE ↓ | mAAE ↓ | FPS ↑ | VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FCOS3D (Camera-only) | - | - | - | - | - | - | - | - | - |
| PointPillars (LiDAR-only) | - | - | - | - | - | - | - | - | - |
| Late Fusion (default) | - | - | - | - | - | - | - | - | - |
| **Late Fusion (tuned)** | **-** | **-** | **-** | **-** | **-** | **-** | **-** | **-** | **-** |
| *BEVFusion (paper full val)* | *0.685+* | *0.714+* | *-* | *-* | *-* | *-* | *-* | *-* | *-* |

*(Ghi chú: điền số liệu trích dẫn chính xác từ bài báo gốc khi tổng hợp ở Ngày 5.)*

---

## Phân công nhóm (3 thành viên)
Xem chi tiết lịch làm việc **Ngày 1 → Ngày 7** tại [docs/huong_dan_sprint_7_ngay.md](docs/huong_dan_sprint_7_ngay.md).
- **TV1:** Dữ liệu, EDA, `FCOS3D` (Camera-only) & hệ thống đánh giá (`evaluate_utils.py`).
- **TV2:** Môi trường Colab Free, `PointPillars` (LiDAR-only), `degradation.py` & `benchmark_speed.py`.
- **TV3:** `late_fusion.py`, tối ưu trọng số trên `mini_train`, trực quan hóa 300 DPI, video demo 2–3 phút & tổng hợp LaTeX.
