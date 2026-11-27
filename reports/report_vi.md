# Báo cáo Đồ án: Khai phá và Phát hiện Mạng lưới Rửa tiền trên Giao dịch Đa kênh sử dụng THGNN-AML

> Bản Markdown tóm tắt song song với file LaTeX chuẩn Overleaf tại [`reports/report_vi.tex`](report_vi.tex). Sau khi chạy thí nghiệm trên Kaggle và đồng bộ bằng `python scripts/sync_kaggle_results.py --bundle results_bundle.zip`, toàn bộ bảng số liệu (`generated_tables.tex`), biểu đồ (`reports/figures/*.png`) và Slide (`reports/THGNN_AML_Presentation_vi.pptx`) sẽ tự động cập nhật.

## 1. Đặt vấn đề & Đóng góp
- Bài toán AML đa kênh trên bộ **IBM Transactions for AML (`HI-Small`, ~5.08M giao dịch)** sở hữu độ mất cân bằng cực lớn (~0.1% giao dịch bẩn), đa kênh thanh toán (*ACH, Wire, Cheque, Credit Card, Cash, Bitcoin, Reinvestment*) và 8 mẫu hình rửa tiền cấu trúc phức tạp.
- **4 Cải tiến của `THGNN-AML`:**
  1. Liên kết thực thể không đồng nhất `Entity-Account-Bank` từ `HI-Small_Accounts.csv`.
  2. Cổng chú ý đa kênh nhạy thời gian liên tục (`Time2Vec` $\Delta t$ + `Channel-Gated Edge Filter` + `Reverse Message Passing`).
  3. Khai phá đặc trưng nhân quả không rò rỉ tương lai bằng `Polars` (`closed="left"` & `join_asof` lùi).
  4. Phân tích hậu nghiệm đủ **8 Typologies**, ma trận chuyển kênh và hệ thống demo thời gian thực `FastAPI + Streamlit`.

## 2. Kiến trúc Thực nghiệm 4 Cấp độ & 3 Ablations
- **Tier 1:** `Raw LightGBM` (đặc trưng giao dịch thô).
- **Tier 2:** `GFP-Lite LightGBM` (đặc trưng thô + đặc trưng khai phá đồ thị thời gian nhân quả).
- **Tier 3:** `Homo Edge-GAT` (GNN đồng nhất có hướng không dùng Entity, Time2Vec, Channel Gate).
- **Tier 4:** `THGNN-AML (Ours)` và 3 biến thể Ablation (`w/o Entity Link`, `w/o Continuous Time2Vec`, `w/o Channel Gate`).

## 3. Hệ thống Biểu đồ Kết quả
- `reports/figures/fig1_benchmark_comparison.png` — Đối sánh 4 cấp độ mô hình.
- `reports/figures/fig2_ablation_study.png` — Phân tích Ablation Study.
- `reports/figures/fig3_typology_recall_heatmap.png` — Recall trên từng mẫu trong 8 Typologies rửa tiền.
- `reports/figures/fig4_cross_channel_transitions.png` — Ma trận chuyển đổi kênh thanh toán.
- `reports/figures/fig5_feature_importance.png` — Top đặc trưng khai phá đồ thị quan trọng nhất.
- `reports/figures/fig6_laundering_case_study.png` — Trực quan hóa mạng lưới rửa tiền đa kênh điển hình.

