# Pipeline xử lý dữ liệu của Nes2Net (CtrSVDD)

Tài liệu này mô tả toàn bộ pipeline từ mã nguồn trong `/dev/shm/Nes2Net` (`datasetsrawboost_TC.py`, `train.py`, `eval.py`, `EER_minDCF.py`, `models/WavLM_Nes2Net.py` & `models/WavLM_Nes2Net_X.py`).

Quy ước biểu diễn kích thước:
* Kích thước **cố định**: ghi rõ số cụ thể (ví dụ `torch.ones((34, 64000))`).
* Kích thước **động**: khai báo biến `= None` (ví dụ `L_raw = None`) hoặc kế thừa từ stage trước.

---

## Sơ đồ tổng quan

```text
[Stage 1: Đọc Input] -> [Stage 2: Preprocess] -> [Stage 3: Batching] -> [Stage 4: Model (4a + 4b)] -> [Stage 5: Loss]
                                                                               |
                                                                               v (khi Eval/Test)
                                                                       [Stage 6: Metric EER / minDCF]
```

---

## Chi tiết từng Stage

### Stage 1: Đọc Input (`SVDD2024.__getitem__` / `eval.py`)
Đọc file âm thanh `.flac` hoặc `.wav`, tự động resample về `16,000 Hz` và gộp thành `1` kênh (`mono=True`) bằng `librosa.load`.

* **Input**:
  * `file_path`: chuỗi đường dẫn file audio (thời lượng bất kỳ).
  * `label`: số nguyên (`1` nếu `"bonafide"`, `0` nếu `"spoof"`).
* **Output**:
  ```python
  L_raw = None  # động = 16000 * số_giây_của_file
  x_raw = np.ones((L_raw,), dtype=np.float32)  # mảng 1D sóng âm
  label = 1  # int (0 hoặc 1)
  ```

---

### Stage 2: Preprocess (`datasetsrawboost_TC.py` / `eval.py`)
Xử lý khác nhau giữa **Train** và **Dev/Eval**:

#### Nhánh Train (`partition == "train"`)
1. `process_Rawboost_feature`: thêm nhiễu tăng cường dữ liệu RawBoost (mặc định `algo=8`: `LnL_convolutive_noise + ISD_additive_noise` song song, rồi `normWav`). Kích thước vẫn giữ `(L_raw,)`.
2. `pad_random(x, max_len=64000)`: cắt ngẫu nhiên 4 giây nếu `L_raw > 64000`, hoặc lặp lại (`np.tile`) rồi cắt nếu `L_raw <= 64000`.
3. Chuyển sang `torch.Tensor`.

* **Input**:
  ```python
  x_raw = np.ones((L_raw,), dtype=np.float32)  # từ Stage 1
  label = 1
  ```
* **Output**:
  ```python
  x_inp = torch.ones((64000,), dtype=torch.float32)  # cố định 4 giây * 16000 Hz
  label = 1
  ```

#### Nhánh Dev / Eval (`partition == "dev"` hoặc `eval.py --test_mode full`)
Không chạy RawBoost, không cắt/pad (giữ nguyên độ dài gốc của file). *(Nếu `eval.py --test_mode 4s` thì output cũng cố định `(64000,)` như nhánh Train).*

* **Input**:
  ```python
  x_raw = np.ones((L_raw,), dtype=np.float32)  # từ Stage 1
  ```
* **Output**:
  ```python
  x_inp = torch.ones((L_raw,), dtype=torch.float32)  # vẫn giữ độ dài động L_raw
  ```

---

### Stage 3: Gom Batch (`DataLoader` + Label Smoothing trong `train.py`)
Gom các mẫu từ Stage 2 thành batch và làm mượt nhãn (`soft_label = label.float() * 0.9 + 0.05` $\rightarrow$ `0.05` hoặc `0.95`).

* **Input**: `B` mẫu `(x_inp, label)` từ Stage 2 (`B = 34` khi Train; `B = 1` khi Dev/Eval vì `L_raw` động).
* **Output**:
  ```python
  # --- Khi Train (kích thước cố định) ---
  B = 34
  L = 64000
  x_batch = torch.ones((34, 64000), dtype=torch.float32)
  label_batch = torch.ones((34,), dtype=torch.int64)
  soft_label = torch.ones((34, 1), dtype=torch.float32)  # giá trị 0.05 hoặc 0.95

  # --- Khi Dev / Eval (batch_size=1, độ dài động) ---
  B_eval = 1
  x_eval = torch.ones((1, L_raw), dtype=torch.float32)
  soft_label_eval = torch.ones((1, 1), dtype=torch.float32)  # chỉ dùng ở Dev để tính val_loss
  ```

---

### Stage 4: Model (`WavLM_Nes2Net_noRes` / `WavLM_Nes2Net_noRes_w_allT`)
Stage này gồm **2 bước liên tiếp** bên trong hàm `forward`:

#### Stage 4a: Front-end + Feature Aggregation (`SSLModel` + `permute`)
1. `wavlm_large` trích xuất `25` hidden states, mỗi tầng có dạng `(B, T, 1024)` (số khung `T` phụ thuộc độ dài `L`).
2. `Feature Aggregation` (`SEA` / `WeightedSum` / `AttM`) gộp `25` tầng thành `(B, T, 1024)`.
3. `permute(0, 2, 1)` đảo chiều kênh lên trước để đưa vào `Conv1d`.

* **Input**:
  ```python
  # Train: torch.ones((34, 64000), dtype=torch.float32)
  # Eval:  torch.ones((1, L_raw), dtype=torch.float32)
  x = x_batch  # (B, L) từ Stage 3
  ```
* **Output**:
  ```python
  T = None  # động theo L (khi L=64000 thì WavLM cho T ≈ 199 frames)
  x_ssl_feat = torch.ones((B, 1024, T), dtype=torch.float32)  # Train: (34, 1024, T)
  ```

#### Stage 4b: Back-end Classifier (`Nested_Res2Net_TDNN`)
1. **Outer Layer**: chia `1024` kênh thành `8` phần `(B, 128, T)`; `7` phần đi qua `7` khối `Bottle2neck` nối tầng (bên trong mỗi `Bottle2neck` lại chia `128` thành `8` phần `16` kênh), nhánh cuối giữ nguyên, rồi `torch.cat` lại thành `(B, 1024, T)`.
2. **Temporal Pooling**:
   * `pool_func='mean'`: lấy trung bình theo trục `T` $\rightarrow$ `(B, 1024)`.
   * `pool_func='ASTP'`: tính mean + std theo trọng số attention $\rightarrow$ `(B, 2048)`.
3. **FC Head**: `nn.Linear(1024, 1)` (hoặc `nn.Linear(2048, 1)`).

* **Input**:
  ```python
  x_ssl_feat = torch.ones((B, 1024, T), dtype=torch.float32)  # từ Stage 4a
  ```
* **Output**:
  ```python
  # Train: torch.ones((34, 1), dtype=torch.float32)
  # Eval:  torch.ones((1, 1), dtype=torch.float32)
  pred = torch.ones((B, 1), dtype=torch.float32)  # logit dự đoán
  ```

---

### Stage 5: Loss (`BinaryFocalLoss` trong `train.py`)
Tính Binary Cross-Entropy với logits, nhân trọng số Focal (`gamma=2.0`, `alpha=0.25`) rồi lấy trung bình toàn batch (`mean()`).

* **Input**:
  ```python
  pred = torch.ones((34, 1), dtype=torch.float32)        # từ Stage 4b
  soft_label = torch.ones((34, 1), dtype=torch.float32)  # từ Stage 3
  ```
* **Output**:
  ```python
  loss = torch.tensor(0.0, dtype=torch.float32)  # scalar 0-D, shape ()
  ```

---

### Stage 6: Đánh giá Metric (`compute_eer` trong `train.py` / `EER_minDCF.py`)
Chạy ở cuối epoch (Validation) hoặc sau khi `eval.py` xuất hết file score. Gom toàn bộ `pred` trên tập dữ liệu thành 2 mảng điểm của lớp thật (`label == 1`) và lớp giả (`label == 0`).

* **Input**:
  ```python
  N_pos = None  # số mẫu bonafide trong tập dev/test
  N_neg = None  # số mẫu spoof trong tập dev/test
  pos_samples = np.ones((N_pos,), dtype=np.float32)  # gom từ pred[label == 1]
  neg_samples = np.ones((N_neg,), dtype=np.float32)  # gom từ pred[label == 0]
  ```
* **Output**:
  ```python
  eer = 0.0     # float (Equal Error Rate)
  mindcf = 0.0  # float (tính thêm ở EER_minDCF.py)
  ```
