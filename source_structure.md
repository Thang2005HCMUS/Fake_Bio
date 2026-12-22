# Cấu trúc Mã nguồn Dự án (Modular Pipeline)

Tài liệu này giúp các thành viên trong nhóm nắm rõ tổ chức mã nguồn, cách chia việc theo từng **Stage**, cách dùng **Abstract + Default + Factory + Config JSON** để phát triển độc lập và test chéo.

---

## 1. Cây thư mục dự án

```text
Final/
├── config/
│   ├── default.json              # Cấu hình mặc định dùng toàn bộ class Default... (để smoke test)
│   └── nes2net_x.json            # Cấu hình mẫu cho mô hình thật (Librosa + RawBoost + WavLM + Nes2Net-X)
├── src/
│   ├── __init__.py
│   ├── pipeline.py               # Nes2NetPipeline (ABC), DefaultNes2NetPipeline, create_pipeline()
│   ├── stage1_input/             # Stage 1: Đọc & resample file âm thanh
│   │   ├── __init__.py
│   │   └── audio_reader.py       # AudioReader (ABC), DefaultAudioReader, create_audio_reader()
│   ├── stage2_preprocess/        # Stage 2: RawBoost + cắt/pad + chuyển Torch Tensor
│   │   ├── __init__.py
│   │   └── preprocessor.py       # AudioPreprocessor (ABC), DefaultAudioPreprocessor, create_preprocessor()
│   ├── stage3_batching/          # Stage 3: Gom batch + tạo soft label
│   │   ├── __init__.py
│   │   └── batch_collator.py     # BatchCollator (ABC), DefaultBatchCollator, create_collator()
│   ├── stage4_model/             # Stage 4: Front-end (4a) + Back-end (4b) + End-to-End Model
│   │   ├── __init__.py
│   │   ├── ssl_frontend.py       # SSLFrontend (ABC), DefaultSSLFrontend, create_ssl_frontend()
│   │   ├── nes2net_backend.py    # SEModule, ASTP, Bottle2neck, NestedRes2NetTDNN (ABC + Default + create_backend)
│   │   └── nes2net_model.py      # WavLMNes2Net (ABC), DefaultWavLMNes2Net, create_model()
│   ├── stage5_loss/              # Stage 5: Hàm mất mát (Binary Focal Loss)
│   │   ├── __init__.py
│   │   └── focal_loss.py         # BinaryFocalLoss (ABC), DefaultBinaryFocalLoss, create_loss()
│   └── stage6_evaluation/        # Stage 6: Tính metric đánh giá (EER, minDCF)
│       ├── __init__.py
│       └── metrics.py            # SpoofingMetrics (ABC), DefaultSpoofingMetrics, create_metrics()
├── tests/
│   ├── __init__.py
│   ├── test_config.py            # Kiểm tra cấu trúc hợp lệ của các file config/*.json
│   ├── test_stage1_input.py      # TestAudioReader
│   ├── test_stage2_preprocess.py # TestAudioPreprocessor
│   ├── test_stage3_batching.py   # TestBatchCollator
│   ├── test_stage4_model.py      # TestSSLFrontend, TestSEModule, TestASTP, TestBottle2neck, TestNestedRes2NetTDNN, TestWavLMNes2Net
│   ├── test_stage5_loss.py       # TestBinaryFocalLoss
│   ├── test_stage6_evaluation.py # TestSpoofingMetrics
│   └── test_smoke.py             # Smoke test toàn bộ pipeline (train step + backward + inference + eval)
├── .github/workflows/
│   └── ci.yml                    # GitHub Actions CI chạy compile-check & pytest tự động
└── main.py                       # Entrypoint đọc --config *.json và chạy train / eval / infer
```

---

## 2. Hợp đồng dữ liệu (Input / Output) giữa các Stage

Mỗi stage bắt buộc giữ đúng định dạng Input/Output dưới đây để ghép nối trơn tru:

| Stage | Class Abstract | Input | Output |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `AudioReader` | `file_path: str`, `label: Optional[int]` | `x_raw: np.ndarray` `(L_raw,)` (`float32`), `label` |
| **Stage 2** | `AudioPreprocessor` | `x_raw: np.ndarray` `(L_raw,)` | `torch.Tensor` `(64000,)` (`train`/`4s`) hoặc `(L_raw,)` (`full`) |
| **Stage 3** | `BatchCollator` | `List[(x_inp, label)]` (`B` mẫu) | `x_batch` `(B, L)`, `label` `(B,)`, `soft_label` `(B, 1)` |
| **Stage 4a** | `SSLFrontend` | `x_batch` `(B, L)` | `x_ssl_feat` `(B, 1024, T)` (`T` động theo `L`) |
| **Stage 4b** | `NestedRes2NetTDNN` | `x_ssl_feat` `(B, 1024, T)` | `logits` `(B, 1)` |
| **Stage 4** | `WavLMNes2Net` | `x_batch` `(B, L)` | `logits` `(B, 1)` |
| **Stage 5** | `BinaryFocalLoss` | `logits` `(B, 1)`, `soft_label` `(B, 1)` | `loss` scalar `()` |
| **Stage 6** | `SpoofingMetrics` | `pos_scores` `(N_pos,)`, `neg_scores` `(N_neg,)` | `(eer: float, mindcf: float)` |

---

## 3. Quy trình chia việc & ghép nối trong nhóm

1. **Kế thừa khuôn mẫu**: Mỗi thành viên nhận 1 stage, tạo class mới kế thừa từ class Abstract (`ABC`) của stage đó (ví dụ `LibrosaAudioReader(AudioReader)`).
2. **Đăng ký vào Factory**: Thêm tên mới vào `registry` trong hàm `create_*()` của stage đó (ví dụ `"librosa": LibrosaAudioReader`).
3. **Test độc lập với phần còn lại dùng `Default...`**:
   * Trong file config riêng (hoặc sửa tạm `config/default.json`), chỉ đổi `"kind"` của stage mình sang tên mới, các stage khác giữ nguyên `"default"`.
   * Chạy `python main.py --config config/default.json --mode train` hoặc `pytest tests/` để kiểm tra ngay xem module mới có khớp shape và chạy thông toàn pipeline hay không.
