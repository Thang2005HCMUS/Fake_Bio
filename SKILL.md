---
name: nes2net-modular-pipeline
description: Quy chuẩn kiến trúc, hợp đồng tensor 6 stage, factory, config JSON và quy trình test/CI cho dự án phát hiện giả mạo âm thanh Nes2Net. Luôn đọc file này trước khi thêm hoặc sửa code trong src/, config/, tests/ hoặc main.py.
---

# Nes2Net Project Skill & Coding Guide

Tài liệu này là **chuẩn mực bám theo** cho mọi thao tác thêm mới, chỉnh sửa hoặc kiểm thử mã nguồn trong dự án.

---

## 1. Triết lý thiết kế (Bắt buộc tuân thủ)

1. **Abstract -> Default -> Real Implementation**:
   * Mọi stage đều có **Abstract Base Class (`ABC`)** định nghĩa khuôn mẫu và hợp đồng Input/Output.
   * Mọi stage đều có **class `Default...`** trả về tensor/array giả lập đúng shape & dtype để các thành viên test chéo độc lập.
   * **Không** ghi đè logic thật vào `Default...`. Khi cài đặt thuật toán thật (ví dụ `LibrosaAudioReader`, `RawBoostPreprocessor`, `WavLMFrontend`, `Nes2NetXBackend`), hãy tạo class mới kế thừa từ `ABC` tương ứng.
2. **Factory Pattern**:
   * Mỗi stage có hàm `create_*(kind: str = "default", **kwargs)` chứa `registry` ánh xạ `kind -> Class`.
   * Class mới tạo xong phải đăng ký vào `registry` của stage đó và export trong `__init__.py`.
3. **Config JSON tự chứa (Self-contained)**:
   * **1 file `.json` trong `config/` = 1 cấu hình đầy đủ cho toàn bộ pipeline** (`pipeline_kind`, `dataset`, `preprocessor`, `batching`, `model`, `loss`, `evaluation`, `train`). Không tách lẻ mỗi module 1 file `.json`.
   * `main.py` nạp 1 file qua `--config <path.json>` và lắp ráp toàn bộ qua các factory.

---

## 2. Hợp đồng dữ liệu 6 Stage (Input / Output Shapes)

Mọi implementation mới **bắt buộc** giữ đúng shape và dtype dưới đây:

| Stage | Thư mục & ABC | Input | Output |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `src/stage1_input/`<br>`AudioReader` | `file_path: str`, `label: Optional[int]` | `x_raw: np.ndarray` shape `(L_raw,)`, `float32` (`L_raw = None` động)<br>`label: Optional[int]` |
| **Stage 2** | `src/stage2_preprocess/`<br>`AudioPreprocessor` | `x_raw: np.ndarray` `(L_raw,)` | `torch.Tensor` `float32`:<br>• `mode in ("train", "4s")`: `(64000,)` (cố định)<br>• `mode == "full"`: `(L_raw,)` (động) |
| **Stage 3** | `src/stage3_batching/`<br>`BatchCollator` | `List[Tuple[torch.Tensor, int]]` (`B` mẫu) | `x_batch`: `(B, L)` (`(34, 64000)` train / `(1, L_raw)` eval)<br>`label_batch`: `(B,)` `int64`<br>`soft_label`: `(B, 1)` `float32` (`0.05` / `0.95`) |
| **Stage 4a** | `src/stage4_model/`<br>`SSLFrontend` | `x_batch`: `(B, L)` | `x_ssl_feat`: `(B, 1024, T)` `float32` (`T` động theo `L`, `T ≈ 199` khi `L=64000`) |
| **Stage 4b** | `src/stage4_model/`<br>`NestedRes2NetTDNN`<br>*(sub-layers: `SEModule`, `ASTP`, `Bottle2neck`)* | `x_ssl_feat`: `(B, 1024, T)` | `logits`: `(B, 1)` `float32` |
| **Stage 4** | `src/stage4_model/`<br>`WavLMNes2Net` | `x_batch`: `(B, L)` | `logits`: `(B, 1)` `float32` |
| **Stage 5** | `src/stage5_loss/`<br>`BinaryFocalLoss` | `logits`: `(B, 1)`, `targets`: `(B, 1)` | `loss`: scalar `()` `float32` (phải gọi được `.backward()`) |
| **Stage 6** | `src/stage6_evaluation/`<br>`SpoofingMetrics` | `pos_scores`: `(N_pos,)`, `neg_scores`: `(N_neg,)` (`N_pos, N_neg` động) | `(eer: float, mindcf: float)` |

---

## 3. Quy tắc Viết Test & CI/CD

1. **Tổ chức file test trong `tests/`**:
   * Mỗi stage có **1 file test riêng**: `test_stage1_input.py`, `test_stage2_preprocess.py`, `test_stage3_batching.py`, `test_stage4_model.py`, `test_stage5_loss.py`, `test_stage6_evaluation.py`.
   * Mỗi class trong stage phải có **1 class `unittest.TestCase` riêng** (ví dụ `test_stage4_model.py` tách riêng `TestSSLFrontend`, `TestSEModule`, `TestASTP`, `TestBottle2neck`, `TestNestedRes2NetTDNN`, `TestWavLMNes2Net`).
   * Luôn giữ `tests/test_config.py` (kiểm tra tính hợp lệ của mọi `config/*.json`) và `tests/test_smoke.py` (chạy thông luồng `train step + backward + infer + eval`).
2. **Quản lý thư viện (`requirements*.txt`) & CI**:
   * `requirements.txt`: Môi trường đầy đủ cho local / GPU.
   * `requirements-ci.txt`: Môi trường nhẹ chỉ dùng **PyTorch CPU** cho GitHub Actions (`.github/workflows/ci.yml`), tuyệt đối không thêm thư viện CUDA/GPU nặng vào `requirements-ci.txt`.

---

## 4. Checklist mỗi khi thêm tính năng / code stage mới

1. Tạo class mới kế thừa `ABC` của stage tương ứng (giữ nguyên type hints & comment shape).
2. Đăng ký `"<tên_mới>"` vào hàm factory `create_*()` và export trong `__init__.py` của stage đó.
3. Tạo hoặc cập nhật file `.json` hoàn chỉnh trong `config/` (hoặc dùng `config/nes2net_x.json`).
4. Thêm unit test kiểm tra factory, shape và dtype vào đúng `Test<ClassName>` trong `tests/test_stage*.py`.
5. Chạy kiểm tra trước khi kết thúc:
   * `python -m compileall -q src tests main.py`
   * `python -m unittest discover -s tests -v` (hoặc `pytest -v tests/`).
