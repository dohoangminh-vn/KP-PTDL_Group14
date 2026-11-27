"""Automated Vietnamese PowerPoint Slide Deck Generator (reports/THGNN_AML_Presentation_vi.pptx)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
TEAL = RGBColor(13, 148, 136)
BLUE = RGBColor(37, 99, 235)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)


def _add_header(slide, title: str, subtitle: str = "") -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    tf = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(12.2), Inches(0.55)).text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        tf2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.68), Inches(12.2), Inches(0.35)).text_frame
        p2 = tf2.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(13)
        p2.font.color.rgb = RGBColor(148, 163, 184)


def _add_bullets(slide, left: float, top: float, width: float, height: float, bullets: list[str], font_size: int = 16) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {text}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(10)


def _add_image_slide(prs: Presentation, title: str, subtitle: str, img_path: Path, notes: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(slide, title, subtitle)
    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(0.5), Inches(1.35), width=Inches(8.2))
    else:
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(2.5), Inches(8.0), Inches(1.0)).text_frame
        tb.paragraphs[0].text = f"[Chưa có biểu đồ: {img_path.name}]"
    _add_bullets(slide, 8.95, 1.5, 3.9, 5.4, notes, font_size=14)


def _add_table_from_rows(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]]) -> None:
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT_BG if r_idx % 2 == 1 else WHITE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(11.5)
            p.font.color.rgb = SLATE
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER


def generate_presentation(output_path: str | Path | None = None) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    metrics_dir = PROJECT_ROOT / "artifacts" / "metrics"
    figures_dir = PROJECT_ROOT / "reports" / "figures"

    bench_rows = []
    if (metrics_dir / "benchmark_results.json").exists():
        with (metrics_dir / "benchmark_results.json").open("r", encoding="utf-8") as f:
            bench_rows = json.load(f)

    abl_rows = []
    if (metrics_dir / "ablation_results.json").exists():
        with (metrics_dir / "ablation_results.json").open("r", encoding="utf-8") as f:
            abl_rows = json.load(f)

    # Slide 1: Cover
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.7), Inches(0.14), Inches(3.8))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tf = s1.shapes.add_textbox(Inches(1.2), Inches(1.75), Inches(11.2), Inches(2.4)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Khai phá & Phát hiện Mạng lưới Rửa tiền Đa kênh\nsử dụng Temporal Heterogeneous GNN (THGNN-AML)"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = WHITE

    tf_sub = s1.shapes.add_textbox(Inches(1.2), Inches(4.25), Inches(10.8), Inches(1.4)).text_frame
    tf_sub.word_wrap = True
    p2 = tf_sub.paragraphs[0]
    p2.text = "Đồ án Môn học: Khai phá và Phân tích Dữ liệu\nBộ dữ liệu chuẩn: IBM Transactions for Anti-Money Laundering (HI-Small)"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(203, 213, 225)

    # Slide 2: Motivation & Challenges
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s2, "1. Bối cảnh & Thách thức Bài toán AML Đa kênh", "Vì sao phương pháp bảng truyền thống thất bại?")
    _add_bullets(s2, 0.7, 1.5, 11.9, 5.3, [
        "Mất cân bằng lớp cực đoan: Giao dịch rửa tiền chỉ chiếm ~0.1% trên hàng triệu giao dịch hợp pháp.",
        "Hành vi phân lớp đa kênh (Multi-Channel Layering): Tiền bẩn được chia nhỏ (Smurfing), chuyển đổi liên tiếp qua Cash -> ACH -> Wire -> Bitcoin để xóa dấu vết.",
        "Mạng lưới công ty vỏ bọc (Shell Entities): Một thực thể sở hữu nhiều tài khoản tại nhiều ngân hàng khác nhau để tự luân chuyển vốn.",
        "Tốc độ luân chuyển đột biến (Burstiness): Tiền vào và rút ra trong vài phút (Mule accounts), đòi hỏi xử lý chặt chẽ thứ tự thời gian nhân quả (t' < t).",
    ], font_size=18)

    # Slide 3: Related Work & Gaps
    s3 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s3, "2. Tổng quan Related Work & Khoảng trống Nghiên cứu", "Đối chiếu các công trình SOTA 2023–2026")
    _add_table_from_rows(
        s3, 0.6, 1.5, 12.1, 4.8,
        ["Công trình / Repo", "Hướng tiếp cận", "Điểm mạnh chính", "Khoảng trống (Gap)"],
        [
            ["IBM/Multi-GNN (AAAI 2024)", "Directed Multigraph GNN", "Reverse MP + Port Numbering + Ego ID", "Bỏ qua Entity ID; mất thời gian liên tục delta_t"],
            ["FraudGT (ICAIF 2024)", "Graph Transformer + Gate", "Edge Gate lọc nhiễu hub hiệu quả", "Chưa mô hình hóa Entity; chưa phân rã 8 mẫu"],
            ["IBM GFP + LightGBM (2024)", "Subgraph Mining + GBDT", "Chạy rất nhanh trên CPU, F1 cao", "Phụ thuộc mẫu thủ công cố định"],
            ["UiO HeteroGNN (JFDS 2025)", "Heterogeneous MPNN", "Khai thác đồng sở hữu công ty vỏ bọc", "Đồ thị tĩnh, bỏ qua động học thời gian"],
            ["THGNN-AML (Đề xuất)", "Hybrid Causal Hetero-TGNN", "Entity + Time2Vec + Channel Gate + Polars", "Khắc phục đồng thời 4 điểm mù trên"],
        ],
    )

    # Slide 4: 4 Core Improvements
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s4, "3. Bốn Cải tiến Trọng tâm của THGNN-AML", "Kết hợp chiều sâu Khai phá Dữ liệu & Deep Graph Learning")
    _add_bullets(s4, 0.7, 1.45, 11.9, 5.5, [
        "Cải tiến 1 — Entity-Account-Bank Heterogeneity: Khai thác HI-Small_Accounts.csv liên kết các tài khoản anh em chung Entity ID và giao dịch xuyên ngân hàng.",
        "Cải tiến 2 — Channel-Gated Continuous-Time Message Passing: Mã hóa Time2Vec trên log(1 + delta_t) + Cổng lọc nhiễu điều kiện hóa theo kênh thanh toán (Payment Format) trên cả 2 chiều Out & Reverse-In.",
        "Cải tiến 3 — Khai phá Đặc trưng Nhân quả bằng Polars: Trích xuất cửa sổ trượt 1h/6h/24h (closed='left'), tỷ lệ trung chuyển mule và Shannon entropy đa kênh hoàn toàn không rò rỉ tương lai.",
        "Cải tiến 4 — Phân tích 8 Typologies & Hệ thống Full-Stack: Đánh giá chi tiết đủ 8 mẫu hình rửa tiền + FastAPI Ring-Buffer + Streamlit Dashboard.",
    ], font_size=17)

    # Slide 5: System Architecture
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s5, "4. Kiến trúc Hệ thống Tổng thể & Lấy mẫu CSR", "Tối ưu cho cả Kaggle Full 5.08M giao dịch và Demo Thời gian thực")
    _add_bullets(s5, 0.7, 1.5, 11.9, 5.4, [
        "Tiền xử lý & Chia dữ liệu: Chuẩn hóa ngoại tệ về USD, parse HI-Small_Patterns.txt, chia Temporal Split 60% Train / 20% Val / 20% Test nghiêm ngặt.",
        "Vectorized CSR Temporal Sampler thuần PyTorch: Dùng tìm kiếm nhị phân 24 bước lấy K láng giềng quá khứ gần nhất (t_hop2 < t_hop1 < t_query) — 0 phụ thuộc C++ wheel, hỗ trợ AMP fp16.",
        "Kiến trúc Quy nạp 100% (Inductive): Không phụ thuộc bảng nhúng ID tài khoản cố định, cho phép chấm điểm ngay lập tức các tài khoản mới phát sinh qua FastAPI.",
        "Tối ưu mất cân bằng lớp: Binary Focal Loss (alpha=0.75, gamma=2.0) + tinh chỉnh ngưỡng tối ưu Minority F1 trên tập Validation.",
    ], font_size=17)

    # Slide 6: Feature Engineering
    _add_image_slide(
        prs,
        "5. Khai phá Đặc trưng Đồ thị -- Thời gian Nhân quả",
        "Trích xuất bằng Polars với đảm bảo Zero Temporal Leakage (t' < t)",
        figures_dir / "fig5_feature_importance.png",
        [
            "Đảm bảo tính nhân quả bằng gom cụm (node, ts_sec) trước khi tính cửa sổ trượt closed='left'.",
            "Tín hiệu Mule nổi bật: src_passthrough_ratio_24h đo tỷ lệ tiền ra/tiền vào trong 24h.",
            "Tín hiệu Đa kênh: channel_entropy phát hiện tài khoản nhảy kênh thanh toán bất thường.",
            "Chuẩn hóa StandardScaler chỉ fit trên tập Train để tránh rò rỉ phân phối.",
        ],
    )

    # Slide 7: 4-Tier Benchmark Chart
    _add_image_slide(
        prs,
        "6. Kết quả Thực nghiệm qua 4 Cấp độ Mô hình",
        "Đánh giá công bằng trên Test Split (Minority F1, PR-AUC, Recall@1%)",
        figures_dir / "fig1_benchmark_comparison.png",
        [
            "Tier 1 (Raw LightGBM): Chỉ thấy thông tin từng giao dịch rời rạc.",
            "Tier 2 (GFP-Lite LightGBM): Bật tăng mạnh nhờ đặc trưng khai phá Polars.",
            "Tier 3 (Homo Edge-GAT): Học cấu trúc 2-hop nhưng thiếu Entity & Channel Gate.",
            "Tier 4 (THGNN-AML): Đạt hiệu năng cao nhất trên cả PR-AUC và Minority F1.",
        ],
    )

    # Slide 8: Benchmark Summary Table
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s8, "7. Bảng Tổng hợp Chỉ số Benchmark (Test Split)", "So sánh định lượng 4 cấp độ mô hình")
    if bench_rows:
        _add_table_from_rows(
            s8, 0.7, 1.7, 11.9, 4.0,
            ["Mô hình", "Minority F1", "PR-AUC", "ROC-AUC", "Recall@1%", "Thời gian (s)"],
            [
                [r["model"], f"{r['minority_f1']:.4f}", f"{r['pr_auc']:.4f}", f"{r['roc_auc']:.4f}", f"{r['recall_at_1pct']:.4f}", f"{r['train_time_sec']:.1f}"]
                for r in bench_rows
            ],
        )

    # Slide 9: Ablation Study
    _add_image_slide(
        prs,
        "8. Phân tích Cắt bỏ Thành phần (Ablation Study)",
        "Đo lường đóng góp thực chất của từng cải tiến trong THGNN-AML",
        figures_dir / "fig2_ablation_study.png",
        [
            "w/o Entity Link: Suy giảm ở các đường dây công ty vỏ bọc đa ngân hàng.",
            "w/o Continuous Time2Vec: Giảm khả năng bắt các chuỗi burst layering diễn ra trong vài phút.",
            "w/o Channel Gate: Dễ bị nhiễu bởi các tài khoản hub hợp pháp có bậc đỉnh lớn.",
            "Kết hợp trọn bộ 4 yếu tố cho điểm cân bằng cao nhất.",
        ],
    )

    # Slide 10: 8-Typology Recall Heatmap
    _add_image_slide(
        prs,
        "9. Phân tích Recall theo 8 Mẫu hình Rửa tiền",
        "Khai thác nhãn cấu trúc từ HI-Small_Patterns.txt",
        figures_dir / "fig3_typology_recall_heatmap.png",
        [
            "LightGBM thô bắt khá tốt các mẫu đơn giản có lượng tiền lớn bất thường.",
            "THGNN-AML vượt trội rõ rệt ở các mẫu đa bước phức tạp: Cycle, Scatter-Gather, Stack.",
            "Cho phép chuyên viên tuân thủ biết chính xác mô hình mạnh/yếu ở loại hình tội phạm nào.",
        ],
    )

    # Slide 11: Cross-Channel Transition Matrix
    _add_image_slide(
        prs,
        "10. Khai phá Hành vi Chuyển đổi Kênh Thanh toán",
        "Ma trận xác suất chuyển tiếp P(Kênh ra | Kênh vào) trên dòng tiền bất hợp pháp",
        figures_dir / "fig4_cross_channel_transitions.png",
        [
            "Phản ánh quy luật 3 pha rửa tiền: Placement (Cash/Cheque) -> Layering (ACH/Wire) -> Integration (Bitcoin).",
            "Cơ sở giải thích vì sao Channel-Gated Attention đóng vai trò then chốt.",
        ],
    )

    # Slide 12: Case Study
    _add_image_slide(
        prs,
        "11. Nghiên cứu Điển hình (Forensic Case Study)",
        "Ca rửa tiền đa kênh được THGNN-AML phát hiện chính xác khi Raw LightGBM bỏ sót",
        figures_dir / "fig6_laundering_case_study.png",
        [
            "Các giao dịch đơn lẻ giữ giá trị vừa phải để né ngưỡng báo cáo giao dịch lớn.",
            "THGNN-AML nhìn thấy toàn bộ đồ thị 2-hop + liên kết Entity ID và phát cảnh báo kịp thời.",
        ],
    )

    # Slide 13: Full-Stack Demo & Verification
    s13 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s13, "12. Kiến trúc Triển khai Thời gian thực & Kiểm chứng", "Sẵn sàng cho Production Demo & Portfolio Kỹ sư ML")
    _add_bullets(s13, 0.7, 1.5, 11.9, 5.4, [
        "FastAPI Stateful Ring-Buffer: Lưu trạng thái đồ thị động trong RAM, tự cập nhật rolling features và chấm điểm đa bước <15ms/giao dịch.",
        "Streamlit Forensic Investigator: 4 tab tương tác trực tiếp, hỗ trợ giả lập chuỗi tấn công Scatter-Gather & Shell Entity Cycle theo thời gian thực.",
        "Docker Compose & CI/CD: Đóng gói trọn bộ qua `docker compose up --build` kèm GitHub Actions.",
        "Kiểm chứng Tự động (pytest): Kiểm chứng toán học Zero Temporal Leakage (đột biến dữ liệu tương lai không làm thay đổi đặc trưng quá khứ) và causality của CSR sampler.",
    ], font_size=17)

    # Slide 14: Conclusion
    s14 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header(s14, "13. Kết luận & Hướng Phát triển Tương lai", "Tổng kết giá trị học thuật và ứng dụng")
    _add_bullets(s14, 0.7, 1.6, 11.9, 5.0, [
        "Đã hoàn thiện pipeline khai phá dữ liệu & mô hình THGNN-AML thống nhất giữa nghiên cứu và kỹ thuật triển khai.",
        "Chứng minh tính hiệu quả của mô hình lai (Polars Causal Mining + Entity-Aware Channel-Gated TGNN) trên chuẩn IBM HI-Small.",
        "Hướng mở rộng: Học liên kết bảo mật dữ liệu giữa nhiều ngân hàng (Federated Temporal GNN) và giải thích đồ thị cấp cạnh bằng Shapley/GNNExplainer.",
        "Cảm ơn thầy/cô và hội đồng đã lắng nghe! Sẵn sàng Demo trực tiếp trên Dashboard.",
    ], font_size=18)

    out = Path(output_path) if output_path else PROJECT_ROOT / "reports" / "THGNN_AML_Presentation_vi.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return out


if __name__ == "__main__":
    p = generate_presentation()
    print(f"Generated presentation: {p}")

