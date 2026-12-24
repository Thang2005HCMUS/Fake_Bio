# Đồ án môn Sinh trắc học – Nhóm 2 (HCMUS, 2026)

> Kho mã nguồn phục vụ **Seminar 2** và **Đồ án cuối kỳ** môn Sinh trắc học – Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

---
--

## 1. Mô tả ngắn và trích dẫn bài báo gốc

*(HM1 phụ trách hoàn thiện phần mô tả chi tiết phương pháp và trích dẫn đầy đủ.)*

* **Bài báo gốc:** T. Liu, D.-T. Truong, R. K. Das, K. A. Lee, and H. Li, *"Nes2Net: A lightweight nested architecture for foundation model driven speech anti-spoofing,"* IEEE Transactions on Information Forensics and Security, vol. 20, pp. 12005–12018, 2025, doi: [10.1109/TIFS.2025.3626963](https://doi.org/10.1109/TIFS.2025.3626963) (arXiv: [2504.05657](https://arxiv.org/abs/2504.05657)).
* **Kho mã nguồn gốc tham chiếu (Apache-2.0 License):**
  * CtrSVDD & WavLM front-end: https://github.com/Liu-Tianchi/Nes2Net
  * ASVspoof 2019/2021, ASVspoof 5, In-the-Wild: https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW
* **Phân định mã tự viết và mã kế thừa:**
  * Phần khung pipeline 6 stage, unit test, `WavLMSSLFrontend` (đảo trục đầu ra `(B, 1024, T)`, sửa lỗi bật `.train()` lúc eval, thêm fallback `torchaudio`), và mô-đun suy luận `src/stage4_model/infer.py` (ánh xạ khóa checkpoint minh bạch, ghi file điểm sạch chống trùng lặp) do nhóm tự xây dựng theo thiết kế của bài báo và đối chiếu mã gốc `Liu-Tianchi/Nes2Net` (`models/WavLM_Nes2Net_X.py`, `easy_inference_demo.py`, `eval.py`, Apache-2.0).

---

## 2. Cấu trúc thư mục

*(HM2 phụ trách rà soát và cập nhật chi tiết cấu trúc tổng thể; xem thêm tài liệu kiến trúc tại [source_structure.md](source_structure.md).)*

```text
Biometrics_Project/
├── config/                    # Cấu hình JSON (default.json cho mock/CI, nes2net_x.json cho mô hình thật)
├── docs/                      # Bài báo gốc và đề Seminar 1, Seminar 2, Đồ án cuối kỳ
├── notebooks/                 # Notebook chạy thử trên Kaggle GPU (đã xóa output trước khi commit)
│   └── 05_demo.ipynb          # [HM5] Demo nạp checkpoint WavLM + Nes2Net-X và xuất file điểm cho HM4
├── Report/Seminar2/           # Mã nguồn LaTeX báo cáo Seminar 2 (khớp template Seminar 1)
├── src/
│   ├── pipeline.py            # Kết nối tổng thể Stage 1 -> Stage 6
│   ├── stage1_input/          # [HM3] Đọc & chuẩn hóa âm thanh 16 kHz mono
│   ├── stage2_preprocess/     # [HM3] RawBoost & cắt/lặp 4s (train) / giữ nguyên độ dài (dev, test)
│   ├── stage3_batching/       # [HM2/HM3] Gom batch & làm mượt nhãn (0.05 / 0.95)
│   ├── stage4_model/          # [HM1 + HM5] WavLM + SEA (ssl_frontend.py), Nes2Net-X, suy luận (infer.py)
│   ├── stage5_loss/           # [HM2] Binary Focal Loss (gamma=2, alpha=0.25)
│   └── stage6_evaluation/     # [HM4] EER, minDCF, FAR/FRR, TAR@FAR, đường DET
├── tests/                     # Unit test & smoke test chạy trên CPU (GitHub Actions CI)
├── main.py                    # Entrypoint CLI (train / eval / infer)
├── requirements.txt           # Phụ thuộc đầy đủ (Train / Eval / Infer)
└── requirements-ci.txt        # Phụ thuộc nhẹ bản CPU cho CI/CD và unit test cục bộ
```

---

## 3. Hướng dẫn cài đặt *(HM5)*

* **Phiên bản Python khuyến nghị:** Python **3.10** hoặc **3.11** (tương thích tốt nhất với `s3prl`, Kaggle GPU và GitHub Actions CI). Khi chỉ chạy unit test trên máy cá nhân (CPU, dùng backbone mock), có thể dùng Python **3.10–3.13**.

### 3.1. Cài đặt nhanh trên máy cá nhân (CPU – viết mã và chạy unit test)

```bash
git clone https://github.com/Thang2005HCMUS/Biometrics_Project.git
cd Biometrics_Project

# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Hoặc trên Linux / macOS:
# python3 -m venv .venv && source .venv/bin/activate

# Cài bản nhẹ (PyTorch CPU + NumPy + pytest)
pip install --upgrade pip
pip install -r requirements-ci.txt
```

### 3.2. Cài đặt đầy đủ (Huấn luyện / Đánh giá / Suy luận với WavLM thật)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý:** Nếu dùng máy có GPU NVIDIA cục bộ, cài trước phiên bản `torch` và `torchaudio` khớp CUDA của máy theo hướng dẫn tại https://pytorch.org/get-started/locally/, sau đó mới chạy `pip install -r requirements.txt`.

### 3.3. Cài đặt trên Kaggle (GPU T4 / P100)

Kaggle đã cài sẵn `torch` và `torchaudio` hỗ trợ CUDA. Trong notebook Kaggle (bật **GPU** và **Internet ON**), chỉ cần cài bổ sung các gói còn thiếu mà không ghi đè PyTorch CUDA:

```bash
pip install -q gdown soundfile librosa s3prl>=0.4.15
```

> **Xác minh thực tế trên Kaggle (`GPU T4`, `Python 3.13.16`, `torch/torchaudio 2.11.0+cu130`, `s3prl 0.4.18`):** `torchaudio >= 2.2` đã loại bỏ `set_audio_backend` và `torchaudio.sox_effects`, còn `torch >= 2.6` đổi mặc định `weights_only=True`. `WavLMSSLFrontend` đã tích hợp sẵn cơ chế nạp trực tiếp `s3prl.upstream.wavlm.hubconf.wavlm_large`, shim tương thích `ensure_torchaudio_s3prl_compat()` và context `weights_only=False` nên nạp khớp 100% checkpoint tác giả trên Kaggle mà không cần hạ phiên bản PyTorch. Nếu `s3prl` vẫn không khả dụng, `backbone_provider="auto"` sẽ tự chuyển sang dự phòng `TorchaudioWavLMWrapper` (`torchaudio.pipelines.WAVLM_LARGE`).

---
# Đồ án môn sinh trắc học HCMUS-2026

## 4. Cách tải và chuẩn bị dữ liệu

### 4.1. Nguồn tải & Giấy phép

Dự án sử dụng bộ dữ liệu **CtrSVDD** (*SVDD Challenge 2024 – Controlled Singing Voice Deepfake Detection*), phát hành theo giấy phép **CC BY-NC-ND 4.0** (chỉ dùng cho nghiên cứu phi thương mại; **tuyệt đối không commit file âm thanh lên GitHub**).

| Tập | Nguồn Zenodo | File nhãn | Kích thước (bytes) | MD5 | File âm thanh |
| :--- | :--- | :--- | ---: | :--- | :--- |
| Train | [Zenodo 10467648](https://zenodo.org/records/10467648) | `train.txt` | `5019516` | `f1e7e1cb297f6128e3f072703dfeb473` | `train_set.zip` |
| Dev | [Zenodo 10467648](https://zenodo.org/records/10467648) | `dev.txt` | `2595588` | `5f713185a1189e85a16630cf6691a8d8` | `dev_set.zip` |
| Test | [Zenodo 12703261](https://zenodo.org/records/12703261) | `test.txt` | `5491332` | `2d6d99bc2e1f4d1be662c75e112a2cd8` | `test_set.zip` |

Thống kê chuẩn theo file nhãn gốc (ba tập **rời nhau hoàn toàn về ca sĩ**):

| Tập | Số ca sĩ | Tổng mẫu | Bona fide | Spoof |
| :--- | ---: | ---: | ---: | ---: |
| Train | 59 | 84.404 | 12.169 | 72.235 |
| Dev | 55 | 43.625 | 6.547 | 37.078 |
| Test (gồm tấn công A14) | 51 | 92.769 | 13.596 | 79.173 |
| Test, có ACESinger (bỏ A14) | 22 | 67.579 | 13.596 | 53.983 |
| Test, không có ACESinger (bỏ A14 — **chính**) | 12 | 64.734 | 10.751 | 53.983 |

### 4.2. Lưu ý thiếu 4 bộ âm thanh trong Train/Dev trên Zenodo & Cách bổ sung

Do ràng buộc bản quyền, gói `train_set.zip` và `dev_set.zip` trên Zenodo `10467648` không bao gồm âm thanh của 4 bộ dữ liệu tiếng Nhật (**Oniku**, **Ofuton**, **Kiritan**, **JVS-MuSiC**):

- **Train**: có sẵn trên Zenodo **73.643 / 84.404** mẫu (`m4singer`: 43.389, `opencpop`: 30.254); thiếu **10.761** mẫu (`oniku`: 4.406, `ofuton`: 3.584, `jvsmusic`: 2.771).
- **Dev**: có sẵn trên Zenodo **32.048 / 43.625** mẫu (`m4singer`: 32.048); thiếu **11.577** mẫu (`kiritan`: 8.818, `jvsmusic`: 2.759).
- **Test**: `test_set.zip` (Zenodo `12703261`) có **đủ 100% — 92.769 / 92.769** mẫu (`m4singer`: 60.426, `kising`: 26.653, `acesinger`: 5.690).

Khi cần huấn luyện đầy đủ toàn bộ tập Train/Dev, tải riêng 4 bộ dữ liệu gốc theo giấy phép tương ứng và cắt đoạn theo timestamp bằng công cụ chính thức [`SVDDChallenge/SVDD_Utils`](https://github.com/SVDDChallenge/SVDD_Utils).

### 4.3. Cấu trúc thư mục dữ liệu & Lệnh kiểm tra (`src/data/check_data.py`)

Cấu trúc thư mục cục bộ khớp với trường `dataset.base_dir` trong `config/nes2net_x.json`:

```text
SVDD2024/
├── train.txt
├── dev.txt
├── test.txt
├── train_set/   # các file *.flac (tải từ train_set.zip)
├── dev_set/     # các file *.flac (tải từ dev_set.zip)
└── test_set/    # các file *.flac (tải từ test_set.zip)
```

Script `src/data/check_data.py` chỉ dùng thư viện chuẩn Python (không cần cài `torch`/`numpy`/`librosa`), hỗ trợ kiểm tra thống kê 5 dòng bảng mục 5, kiểm tra trùng ca sĩ, quét file thiếu và xuất manifest tập mẫu nhỏ:

```bash
python -m src.data.check_data \
  --train_labels /path/to/SVDD2024/train.txt \
  --dev_labels /path/to/SVDD2024/dev.txt \
  --test_labels /path/to/SVDD2024/test.txt \
  --audio_root /path/to/SVDD2024 \
  --output_json out/ctrsvdd_summary.json \
  --subset_manifest out/test_mini.txt
```

### 4.4. Chuẩn bị tập mẫu nhỏ dùng chung trên Kaggle Dataset riêng tư (`notebooks/03_data.ipynb`)

Chạy `notebooks/03_data.ipynb` trên máy cá nhân hoặc Kaggle để:
1. Tải & xác minh MD5 3 file nhãn gốc từ Zenodo (hỗ trợ tái sử dụng file offline trong `/kaggle/input`).
2. Đối chiếu bảng thống kê mục 5 và khẳng định 3 tập không trùng ca sĩ.
3. Sinh **tập mẫu nhỏ dùng chung** (`seed = 42`, chỉ lấy từ các nguồn có sẵn trên Zenodo) tại `ctrsvdd_mini_shared/`:
   - `train.txt`: **68 mẫu** (34 bona fide + 34 spoof = 2 batch `batch_size = 34`) cho HM2 chạy thử `02_train.ipynb`.
   - `dev.txt`: **40 mẫu** (20 bona fide + 20 spoof) cho validation nhanh.
   - `test.txt`: **100 mẫu** (50 bona fide + 50 spoof, giao thức chính `wo_acesinger`) cho HM4/HM5 chạy thử `05_demo.ipynb`.
4. Nếu đặt biến môi trường `CTRSVDD_AUDIO_ROOT` (hoặc gắn dataset chứa `train_set/`/`dev_set/`/`test_set/` trong `/kaggle/input`), notebook tự động copy các file âm thanh tương ứng và tạo sẵn `dataset-metadata.json`.

Upload thư mục `ctrsvdd_mini_shared/` thành **Kaggle Dataset ở chế độ Private** và chia sẻ quyền xem cho cả 5 thành viên nhóm. **Lưu ý:** luôn xóa sạch output notebook trước khi commit và không đưa file âm thanh, trọng số mô hình hay `kaggle.json` lên GitHub.

### 4.5. Nguồn mã kế thừa (Hạng mục Dữ liệu – HM3)

- **Kế thừa từ mã gốc (ghi rõ nguồn & giấy phép ở đầu từng file):**
  - [`Liu-Tianchi/Nes2Net`](https://github.com/Liu-Tianchi/Nes2Net) (Apache-2.0 License): `datasetsrawboost_TC.py` và `RawBoost.py` được tham chiếu/kế thừa trong `src/stage1_input/audio_reader.py` (`LibrosaAudioReader`), `src/stage2_preprocess/rawboost.py` (`RawBoostConfig`, các hàm nhiễu RawBoost, `algo = 8` song song `1||2`), `src/stage2_preprocess/preprocessor.py` (`RawBoostPreprocessor`), và `src/data/dataset.py` (`CtrSVDDDataset`).
  - [`TakHemlata/RawBoost-antispoofing`](https://github.com/TakHemlata/RawBoost-antispoofing) (Hemlata Tak et al., ICASSP 2022): thuật toán tăng cường dữ liệu RawBoost gốc.
- **Nhóm tự cài đặt:** kiến trúc `ABC`/Factory theo `SKILL.md` cho Stage 1–2 (bao gồm lazy import `librosa`/`scipy` phục vụ CI nhẹ), sửa tương thích NumPy 2.x và bảo vệ biên zero-signal/file rỗng, `src/data/protocol.py`, `src/data/check_data.py`, `tests/test_data.py` và `notebooks/03_data.ipynb`.
## 6. Trạng thái hiện tại và các việc còn lại

*(HM4 phụ trách tổng hợp trạng thái toàn nhóm trước khi nộp.)*

* **[HM5 – Suy luận]:** Đã hoàn thành toàn bộ hạng mục Seminar 2: khung LaTeX Seminar 2 (`Report/Seminar2/`), cập nhật `requirements.txt`, cài đặt `WavLMSSLFrontend` (`SEA`/`WeightedSum`/`AttM` + shim tương thích `s3prl` trên PyTorch/torchaudio 2.11 + fallback `torchaudio`), mô-đun suy luận `src/stage4_model/infer.py`, 12 unit test trong `tests/test_stage4_infer_hm5.py`, phần hướng dẫn cài đặt + lệnh demo trong `README.md`, báo cáo `code_hm5.tex` & `plan_hm5.tex`, và đã kiểm chứng thành công `notebooks/05_demo.ipynb` trên Kaggle GPU Tesla T4 (nạp khớp `1.050/1.050` khóa checkpoint `WavLM_Nes2Net_X_seed42.pt`, chấm điểm 5 mẫu `bona fide` + 5 mẫu `spoof` `A09`–`A13`, xuất file điểm đạt `[PASS]` chuẩn cho HM4). Việc còn lại (Ngày 9–10): review chéo PR của HM4, ghép back-end tự viết của HM1 và ghép báo cáo PDF hoàn chỉnh khi đủ 5 thành viên.

---

## 7. Phân công thành viên

*(HM1 phụ trách rà soát và cập nhật tỷ lệ thực tế trước khi nộp.)*

| Thành viên | MSSV | Hạng mục | Nhánh Git | Review chéo | Tỷ lệ dự kiến |
|---|---|---|---|---|---|
| Đoàn Hải Nam | 23122011 | HM1 – Mô hình (`Nes2Net`, `Nes2Net-X`) | `hm1-model` | HM5 | 20% |
| Đoàn Quang Thắng | 23122051 | HM2 – Huấn luyện (`train`, `focal_loss`) | `hm2-train` | HM1 | 20% |
| Lê Thái Ngọc | 23122012 | HM3 – Dữ liệu (`CtrSVDD`, `RawBoost`) | `hm3-data` | HM2 | 20% |
| Kpuih Thuing | 23122054 | HM4 – Đánh giá (`EER`, `TAR@FAR`, `DET`) | `23122054-hm4-eval` | HM3 | 20% |
| Nguyễn Tấn Tài | 23122050 | HM5 – Suy luận (`WavLM + SEA`, `infer`) | `23122050-hm5-infer` | HM4 | 20% |
