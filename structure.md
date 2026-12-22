# Cấu trúc các Class trong Nes2Net (`models/`)

Tài liệu này phân tích chi tiết phân cấp các class trong `models/WavLM_Nes2Net.py` (và đối chiếu với `WavLM_Nes2Net_X.py`, `WavLM_Nes2Net_X_SeLU.py`) để làm rõ **class nào là thành phần/layer con** và **class nào là model hoàn chỉnh**.

---

## 1. Phân cấp lồng nhau (Hierarchy)

Trong `models/WavLM_Nes2Net.py` có tổng cộng **6 class**, tổ chức theo cấu trúc từ ngoài vào trong như sau:

```text
WavLM_Nes2Net_noRes                  <-- [MODEL HOÀN CHỈNH (End-to-End)]
├── SSLModel                         <-- [Front-end + Feature Aggregation]
│   └── wavlm_large (s3prl)          <-- Speech Foundation Model (25 hidden layers, dim=1024)
│
└── Nested_Res2Net_TDNN              <-- [Back-end Classifier hoàn chỉnh (Outer Layer + Pooling + FC)]
    ├── Bottle2neck (x (s1 - 1) cái) <-- [Nested Layer] (mỗi nhánh của Outer Layer gọi 1 Bottle2neck)
    │   └── SEModule                 <-- [Sub-layer] Squeeze-and-Excitation (channel attention)
    ├── ASTP                         <-- [Sub-layer] Attentive Statistics Pooling (khi pool_func='ASTP')
    └── nn.Linear                    <-- [Sub-layer] Classifier head đầu ra (1024->1 hoặc 2048->1)
```

---

## 2. Chi tiết từng Class trong `models/WavLM_Nes2Net.py`

### A. Model hoàn chỉnh (End-to-End)

#### `WavLM_Nes2Net_noRes(args, device)`
* **Vai trò**: **Model hoàn chỉnh (Top-level Model)** nhận đầu vào là waveform thô và trả ra logit dự đoán thật/giả.
* **Thành phần con bên trong**:
  * `self.ssl_model = SSLModel(...)`
  * `self.Nested_Res2Net_TDNN = Nested_Res2Net_TDNN(...)`
* **Luồng xử lý (`forward`)**:
  1. Waveform `(B, L)` đi qua `SSLModel` $\rightarrow$ đặc trưng `(B, T, 1024)`.
  2. Hoán vị trục thành `(B, 1024, T)`.
  3. Đưa vào `Nested_Res2Net_TDNN` $\rightarrow$ logit `(B, 1)`.

---

### B. Hai khối chính cấp 1 (nằm trực tiếp trong Model hoàn chỉnh)

#### 1. `SSLModel(device, args)` — Front-end + Feature Aggregation
* **Vai trò**: Lớp trích xuất đặc trưng từ Speech Foundation Model (`wavlm_large` của `s3prl`, gồm `n_layer = 25`, `out_dim = 1024`) và gộp các hidden states theo tham số `args.agg`:
  * `'SEA'`: Squeeze-and-Excitation Aggregation (`_SE_merge`).
  * `'WeightedSum'`: Tổng có trọng số học được (`_weighted_sum`).
  * `'AttM'`: Attentive Merging (`_Att_merge`).
* **Là layer trong**: `WavLM_Nes2Net_noRes`.

#### 2. `Nested_Res2Net_TDNN(...)` — Back-end Classifier
* **Vai trò**: **Back-end hoàn chỉnh** thay thế cho cụm `[DR Layer + Classifier]` truyền thống. Nếu đã có sẵn embedding `(B, 1024, T)` thì có thể dùng riêng class này như một back-end độc lập.
* **Cơ chế bên trong**:
  1. **Outer Layer (lớp ngoài của Nes2Net)**: Chia `1024` kênh thành `s1 = Nes_ratio[0]` phần (mỗi phần `C = 1024 // s1` kênh). Giữ nguyên nhánh cuối `spx[-1]`, còn `s1 - 1` nhánh trước đi qua `s1 - 1` khối `Bottle2neck` nối tiếp nhau dạng phân cấp (`sp = sp + spx[i]`), sau đó `concat` lại thành `1024` kênh.
  2. **Temporal Pooling**:
     * `'mean'`: `torch.mean(out, dim=-1)` $\rightarrow$ `(B, 1024)`.
     * `'ASTP'`: dùng class `ASTP` $\rightarrow$ `(B, 2048)`.
  3. **Classification Head**: `self.fc` (`nn.Linear`) $\rightarrow$ `(B, 1)`.
* **Là layer trong**: `WavLM_Nes2Net_noRes`.

---

### C. Các Layer / Building Block cấp 2 & 3 (nằm trong Back-end)

#### 3. `Bottle2neck(inplanes, planes, kernel_size, dilation, scale, SE_ratio)` — Nested Layer
* **Vai trò**: **Nested Layer** (tương ứng khối $K_i(\cdot)$ trong bài báo), xử lý từng nhánh `C` kênh từ Outer Layer.
* **Cơ chế bên trong**:
  1. `Conv1d(kernel=1)` $\rightarrow$ chia thành `scale = Nes_ratio[1]` nhóm (mỗi nhóm `width` kênh).
  2. Chạy cấu trúc Res2Net nội bộ qua `scale - 1` lớp `Conv1d(kernel_size=3, dilation=dilation)` $\rightarrow$ `concat` lại.
  3. `Conv1d(kernel=1)` $\rightarrow$ đi qua `SEModule` $\rightarrow$ cộng kết nối dư (`out += residual`).
* **Là layer trong**: `Nested_Res2Net_TDNN` (được lưu trong `self.Build_in_Res2Nets`).

#### 4. `SEModule(channels, SE_ratio=8)` — Channel Attention Layer
* **Vai trò**: Khối Squeeze-and-Excitation 1D (`AdaptiveAvgPool1d(1)` $\rightarrow$ `Conv1d` giảm chiều $\rightarrow$ `ReLU` $\rightarrow$ `Conv1d` khôi phục chiều $\rightarrow$ `Sigmoid`), nhân trọng số theo từng kênh.
* **Là layer trong**: `Bottle2neck` (`self.se`).

#### 5. `ASTP(in_dim, bottleneck_dim=128, global_context_att=False)` — Pooling Layer
* **Vai trò**: Attentive Statistics Pooling, tính `mean` và `std` có trọng số attention theo trục thời gian rồi ghép lại (gấp đôi số kênh: `1024` $\rightarrow$ `2048`).
* **Là layer trong**: `Nested_Res2Net_TDNN` (`self.pooling`, chỉ khởi tạo khi `pool_func == 'ASTP'`).

---

## 3. Đối chiếu tên Class giữa 3 file trong `models/`

Cả 3 file đều giữ nguyên 5 class thành phần (`SSLModel`, `SEModule`, `ASTP`, `Bottle2neck`, `Nested_Res2Net_TDNN`), chỉ khác tên **Class Model hoàn chỉnh** và chi tiết bên trong `Bottle2neck` / hàm kích hoạt:

| File | Class Model hoàn chỉnh | Điểm khác biệt chính |
| :--- | :--- | :--- |
| `models/WavLM_Nes2Net.py` | `WavLM_Nes2Net_noRes` | **Nes2Net** gốc: `Bottle2neck` dùng cộng dồn (`Conv1d`) và `ReLU`. |
| `models/WavLM_Nes2Net_X.py` | `WavLM_Nes2Net_noRes_w_allT` | **Nes2Net-X**: `Bottle2neck` dùng `torch.cat` + `Conv2d` + `weighted_sum` học được. |
| `models/WavLM_Nes2Net_X_SeLU.py` | `WavLM_Nes2Net_SE_cat_SeLU` | Giống `WavLM_Nes2Net_X` nhưng đổi `ReLU` sang `SeLU`. |
