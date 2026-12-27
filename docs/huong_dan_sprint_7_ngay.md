# Hướng dẫn chi tiết Sprint 7 ngày (3 thành viên — Colab Free)

Mục tiêu sau 7 ngày: **Hoàn tất 100% mã nguồn, thực nghiệm trên `nuScenes v1.0-mini`, biểu đồ 300 DPI, ảnh trực quan 4 cột và video demo 2–3 phút**, sau đó chuyển thẳng sang viết báo cáo LaTeX trên Overleaf.

## Quy ước làm việc nhóm
- **Git nhánh riêng:** TV1 dùng `tv1/eda-camera`, TV2 dùng `tv2/setup-lidar`, TV3 dùng `tv3/late-fusion`. Merge vào `main` qua Pull Request ngắn vào cuối ngày.
- **Google Drive chung:** `/MyDrive/AI_oto_fusion/` (share Editor cho cả 3 người). Không tải lặp `v1.0-mini.tgz` nhiều lần.
- **Họp nhanh 10 phút mỗi tối:** Báo 3 ý (*đã xong gì / file nào đã đẩy lên Drive / có lỗi chặn tiến độ không*).
- **Quy tắc tiết kiệm GPU Colab Free:** Chỉ bật **T4 GPU** khi chạy notebook `02`, `03`, `04` (inference). Mọi bước `Late Fusion`, `NuScenesEval`, vẽ biểu đồ và `pytest` đều chạy trên **CPU** để không cạn quota!

---

## Ngày 1 — Khởi tạo hạ tầng & bộ dữ liệu chung
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Tạo GitHub repo, push toàn bộ thư mục dự án<br>- Tạo Google Drive `/MyDrive/AI_oto_fusion/` với 4 thư mục con: `data/nuscenes`, `checkpoints`, `results/predictions`, `results/figures`<br>- Tải `v1.0-mini.tgz` (~3.9 GB) từ [nuscenes.org](https://www.nuscenes.org/), upload và giải nén vào `data/nuscenes/`<br>- Tạo branch `tv1/eda-camera` | Mở `notebooks/01_eda_nuscenes_mini.ipynb`, chạy thử cell khởi tạo `NuScenes(version='v1.0-mini')` | Link GitHub + Drive chung; đủ 10 scenes / 404 samples |
| **TV2** | - Tạo branch `tv2/setup-lidar`<br>- Mở `notebooks/02_setup_mmdet3d_colab.ipynb` trên Colab (**T4 GPU**)<br>- Cài `openmim`, `mmengine`, `mmcv`, `mmdet`, `mmdet3d` tương thích PyTorch/CUDA hiện hành của Colab<br>- Tải pretrained `.pth` của `FCOS3D` và `PointPillars` về `checkpoints/` trên Drive<br>- Gửi bản ghi exact version (`torch`, `cuda`, `mmcv`, `mmdet3d`) vào nhóm chat | Kiểm tra `!nvidia-smi`, `import mmdet3d; print(mmdet3d.__version__)` không lỗi | Notebook 02 chạy xanh; 2 file `.pth` nằm trên Drive |
| **TV3** | - Tạo branch `tv3/late-fusion`<br>- Đọc kỹ `src/late_fusion.py` & `configs/experiment_config.yaml`<br>- Chạy unit test CPU cho Late Fusion<br>- Tạo project trên **Overleaf**, upload thư mục `report/`, đổi Compiler sang **XeLaTeX** và bấm compile kiểm tra tiếng Việt | `pytest tests/test_late_fusion.py -v` | Unit test pass 100%; project Overleaf biên dịch PDF sạch |

---

## Ngày 2 — EDA, Oracle Check & Chạy 2 mô hình gốc (`FCOS3D`, `PointPillars`)
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Chạy toàn bộ `01_eda_nuscenes_mini.ipynb`: thống kê 10 lớp, phân bố khoảng cách, số điểm LiDAR trong GT box, kiểm tra overlap `mini_train`/`mini_val` với `train`/`val`<br>- Chạy **Oracle Check** (`GT boxes → NuScenesEval` phải đạt `mAP ≈ 1.0, NDS ≈ 1.0`)<br>- Chạy `03_eval_camera_fcos3d.ipynb` (chế độ `clean`) trên `mini_train` & `mini_val` | `src/evaluate_utils.py` | Biểu đồ EDA + `fcos3d_mini_train.json` + `fcos3d_mini_val.json` |
| **TV2** | - Chạy `04_eval_lidar_pointpillars.ipynb` (chế độ `clean`) trên `mini_train` & `mini_val`<br>- Đo `Latency (ms)`, `FPS`, `Peak VRAM (GB)` cho cả `PointPillars` và `FCOS3D` trên cùng 1 phiên T4 bằng `src/benchmark_speed.py` | `results/speed_benchmark.csv` | `pointpillars_mini_train.json` + `pointpillars_mini_val.json` + file benchmark tốc độ |
| **TV3** | - Sau khi TV1 & TV2 đẩy JSON lên Drive, chạy `src/visualize.py` trên 2 frame mẫu (`scene-0103`, `scene-0916`)<br>- Kiểm tra trực quan 3D boxes chiếu lên `CAM_FRONT` và BEV có bị lệch trục `x/y/z` hay ngược góc `yaw` không<br>- Báo ngay cho nhóm nếu phát hiện lệch hệ tọa độ | 2 ảnh sanity check lưu tại `results/figures/` | Xác nhận hình học 3D box chính xác 100% |

---

## Ngày 3 — Chạy Late Fusion & Grid Search trên `mini_train`
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Chạy `NuScenesEval` (trên CPU) cho `fcos3d_mini_val.json` và `pointpillars_mini_val.json`<br>- Lưu đầy đủ `mAP`, `NDS`, `mATE..mAAE`, AP theo 10 lớp<br>- Ghi chú các lỗi điển hình của `FCOS3D` | `src/evaluate_utils.py` | `metrics_fcos3d_clean.json`, `metrics_pointpillars_clean.json` |
| **TV2** | - Chạy `src/degradation.py` (`seed=42`) tạo:<br>  1. Ảnh giảm sáng 70% (mô phỏng đêm) cho `mini_val`<br>  2. Đám mây điểm LiDAR giữ ngẫu nhiên 50% điểm cho `mini_val`<br>- Kiểm tra thủ công 1 ảnh tối & 1 file `.pcd.bin` đã giảm đúng 50% điểm | Kiểm tra kích thước array sau subsample | Bộ dữ liệu stress-test của `mini_val` sẵn sàng trên Drive |
| **TV3** | - Mở `05_late_fusion_and_analysis.ipynb` (CPU)<br>- Chạy grid search `(w_L, w_C, dist_thresh, tau_cam)` trên **8 scenes `mini_train`** (tuyệt đối không tune trên `mini_val`)<br>- Chạy tham số mặc định và tham số tối ưu trên `mini_val` → xuất JSON & đánh giá bằng `NuScenesEval` | `late_fusion_default_mini_val.json`, `late_fusion_tuned_mini_val.json` | Bảng so sánh đầu tiên Camera vs LiDAR vs Fusion |

---

## Ngày 4 — Stress-test độ bền vững (3 kịch bản cốt lõi)
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Trong `03_eval_camera_fcos3d.ipynb`, bật `MODE = "dark"` (ảnh giảm sáng 70%) trên `mini_val`<br>- Xuất `fcos3d_dark_mini_val.json` và chạy `NuScenesEval` | `results/predictions/fcos3d_dark_mini_val.json` | Số liệu `FCOS3D` dưới điều kiện tối |
| **TV2** | - Trong `04_eval_lidar_pointpillars.ipynb`, bật `MODE = "lidar50"` (thưa 50% điểm) trên `mini_val`<br>- Xuất `pointpillars_lidar50_mini_val.json` và chạy `NuScenesEval`<br>- *(Bonus tùy chọn)* Nếu xong sớm và dư quota GPU, thử chạy `BEVFusion`; quá 1 giờ lỗi thì dừng | `results/predictions/pointpillars_lidar50_mini_val.json` | Số liệu `PointPillars` dưới LiDAR thưa |
| **TV3** | - Chạy `Late Fusion` (tham số tối ưu Ngày 3) cho:<br>  • *Cam tối + LiDAR gốc*<br>  • *Cam gốc + LiDAR 50%*<br>- Đánh giá cả 2 và gộp toàn bộ kết quả thành 1 file duy nhất `results/metrics_summary.csv` | `results/metrics_summary.csv` | Đủ dữ liệu định lượng cho toàn bộ kịch bản |

---

## Ngày 5 — Phân tích khoảng cách & Xuất biểu đồ 300 DPI
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Chạy đánh giá theo khoảng cách (`0–20m`, `20–40m`, `>40m`) bằng `src/evaluate_utils.py`<br>- Xuất `results/metrics_by_distance.csv` + bảng số lượng GT từng lớp trên `mini_val` | `results/metrics_by_distance.csv` | Phân tích định lượng khoảng cách & hạn chế cỡ mẫu |
| **TV2** | - Lập bảng đối chiếu kết quả `mini_val` vs số liệu công bố trong paper gốc (`FCOS3D`, `PointPillars`, `BEVFusion`)<br>- Kiểm tra lại DOI/BibTeX trong `report/refs.bib`<br>- Hoàn thiện bảng thông số phần cứng (`speed_benchmark.csv`) | `report/refs.bib` | Bảng tham chiếu chuẩn học thuật + bảng tốc độ |
| **TV3** | - Xuất **6 biểu đồ vector PDF / PNG 300 DPI** vào `results/figures/`:<br>  1. `mAP` & `NDS` tổng<br>  2. 5 chỉ số TP errors (`mATE..mAAE`)<br>  3. AP theo lớp<br>  4. `mAP` theo khoảng cách<br>  5. Stress-test (Clean vs Cam tối vs LiDAR 50%)<br>  6. Trade-off `NDS vs FPS` | `results/figures/*.pdf` | Đủ 6 biểu đồ sắc nét sẵn sàng nhúng vào LaTeX |

---

## Ngày 6 — Ảnh định tính 4 cột & Video Demo 2–3 phút
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Rà soát `scene-0103` & `scene-0916`, chọn **2 frame tốt nhất** (Fusion vượt trội rõ) và **1 frame lỗi** (*failure case*)<br>- Ghi rõ `sample_token` + nguyên nhân sai lệch | Gửi danh sách 3 token vào nhóm | Cơ sở làm hình định tính & mục Thảo luận |
| **TV2** | - Viết kịch bản thuyết minh video **2–3 phút** (`0:00–0:30` bài toán, `0:30–1:45` demo 2×2, `1:45–2:30` bảng kết quả & stress-test, `2:30–2:50` kết luận)<br>- Soạn dàn ý Slide 10–12 phút (12–14 slides)<br>- Thu voice-over / chuẩn bị phụ đề | `docs/kich_ban_demo.md` | Kịch bản video & dàn ý slide |
| **TV3** | - Render 3 ảnh so sánh 4 cột (`GT / Cam / LiDAR / Fusion`) ở 300 DPI<br>- Xuất video chuỗi frame **grid 2×2** có overlay tên mô hình, FPS và số box phát hiện<br>- Ghép âm thanh/phụ đề thành **`results/demo_fusion.mp4` (1080p, 2–3 phút)** | `results/demo_fusion.mp4` | Đủ ảnh qualitative + video demo hoàn chỉnh |

---

## Ngày 7 — Kiểm thử tái lập & Bàn giao viết báo cáo LaTeX
| Thành viên | Checklist việc cần làm | Lệnh / File kiểm tra | Đầu ra cuối ngày |
| :---: | :--- | :--- | :--- |
| **TV1** | - Restart runtime & chạy lại `01` và `03` kiểm tra không lỗi đường dẫn cứng<br>- Điền bảng kết quả thật vào `README.md` kèm link Colab/Drive/Video<br>- Merge nhánh vào `main` | GitHub `main` | Repo hoàn chỉnh, tái lập được |
| **TV2** | - Chạy lại kiểm chứng `02` và `04`<br>- Xác nhận mọi file JSON trong `results/predictions/` có **cùng 81 `sample_token`** của `mini_val`<br>- Gắn Git tag `v1.0-experiments-done` | `git tag v1.0-experiments-done` | Đảm bảo nhất quán dữ liệu 100% |
| **TV3** | - Upload `report/` + `results/figures/` lên Overleaf<br>- Biên dịch thử bằng **XeLaTeX** (Times New Roman 12pt, giãn dòng 1.2)<br>- Họp nhóm 15 phút chốt lịch viết báo cáo theo `report/sections/01..06.tex` | Overleaf PDF build xanh | **Kết thúc Sprint 7 ngày — Bắt đầu viết báo cáo!** |
