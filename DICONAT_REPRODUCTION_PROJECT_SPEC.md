# Đặc tả dự án tái lập DiCoNAT

- **Dự án** DiCoNAT Reproduction
- **Thư mục repository** `diconat-reproduction`
- **Stack triển khai** Python 3.12, PyTorch và uv
- **Nền tảng** Ubuntu server qua SSH và Ubuntu trong WSL2 trên Windows
- **Phần cứng** Một NVIDIA GPU mỗi tiến trình training, kiểm tra đủ VRAM ở §14.5

> Đây là tài liệu thiết kế để triển khai repository, không phải repository đã có mã nguồn chạy được. Tài liệu mô tả cấu trúc đến từng file, hợp đồng hành vi, lệnh setup, giao diện lệnh dự kiến, thư mục dữ liệu/kết quả/checkpoint và tiêu chí nghiệm thu. Không có implementation model hoặc training loop trong tài liệu này. Các lệnh `diconat ...` chỉ trở thành lệnh thực thi sau khi các module tương ứng được xây dựng.

Bản này là đặc tả triển khai có hiệu lực duy nhất. Hai đầu vào để bắt đầu triển khai là tài liệu này và `diconat_model_paper.pdf`. Các nguồn ở §18 dùng để truy vết các lựa chọn kỹ thuật. Các thông số và giao diện triển khai cần thiết được ghi trực tiếp tại đây. Mọi lệnh cài đặt, sinh artifact và nghiệm thu trong tài liệu là công việc của giai đoạn triển khai tương ứng (§8.15), chưa được thực thi trong lần hoàn thiện đặc tả.

## Mục lục

1. [Mục tiêu, phạm vi và mức bảo đảm](#s01)
2. [Recipe, thông số paper và quyết định tái lập](#s02)
3. [Mô hình chính và năm ablation](#s03)
4. [Thiết kế phần mềm và nguyên tắc cấu hình](#s04)
5. [Setup Ubuntu server và WSL2](#s05)
6. [Chuẩn bị GoPro và HIDE](#s06)
7. [Cấu trúc repository đầy đủ](#s07)
8. [Nhiệm vụ và nội dung của từng file](#s08)
9. [Cấu trúc lưu trữ kết quả, checkpoint và báo cáo](#s09)
10. [Hợp đồng cấu hình và chuyển máy](#s10)
11. [Training, ngắt, checkpoint và resume](#s11)
12. [Evaluation và báo cáo khoa học](#s12)
13. [Giao diện lệnh và quy trình sử dụng](#s13)
14. [Kiểm thử và tiêu chí nghiệm thu](#s14)
15. [Trình tự triển khai](#s15)
16. [Tạo sẵn các thư mục làm việc](#s16)
17. [Quy tắc vận hành và xử lý lỗi](#s17)
18. [Danh mục nguồn](#s18)
19. [Phụ lục A. Kiến trúc và khởi tạo đầy đủ](#app-a)

<a id="s01"></a>

## 1. Mục tiêu, phạm vi và mức bảo đảm

### 1.1. Kết quả dự án cần tạo ra

1. Một bản tái triển khai DiCoNAT dựa trên paper, có truy vết nguồn của từng quyết định quan trọng.
2. Huấn luyện mô hình chính trên GoPro train; đánh giá GoPro test và HIDE test.
3. Huấn luyện riêng năm biến thể tiêu biểu; đánh giá từng biến thể trên GoPro test.
4. Cùng một codebase chạy trên Ubuntu server và WSL2 Ubuntu, sau khi môi trường đã được kiểm tra tương thích.
5. Cho phép yêu cầu dừng giữa epoch, lưu trạng thái nhất quán và tiếp tục từ checkpoint.
6. Kết quả có thể kiểm tra lại: cấu hình, danh tính dữ liệu, code, môi trường, checkpoints, metric từng ảnh, bảng tổng hợp và ảnh minh họa.
7. Ghi lịch sử train theo step/epoch và lịch sử GoPro evaluation; vẽ đường cong hội tụ của từng run, so sánh cả sáu mô hình theo epoch, update và thời gian GPU được cấp; theo dõi trực tiếp qua TensorBoard. Các lần ngắt/chuyển máy vẫn thuộc cùng một đường cong chính thức.

Phạm vi này tập trung vào phục hồi ảnh và năm ablation được chọn. Các benchmark của mọi phương pháp khác trong paper, YOLOv8 object detection và user study chưa nằm trong phiên bản đầu. DDP, chạy một mô hình trên nhiều GPU, giao diện web quản lý GPU và Windows Python native cũng không thuộc phạm vi phiên bản đầu.

### 1.2. Ba việc phải được đánh giá riêng

| Khía cạnh | Tiêu chí của dự án | Giới hạn |
|---|---|---|
| Tái triển khai phương pháp | Bám mô tả, ghi nguồn và giả định; kiểm tra toán học và luồng dữ liệu | Chưa có mã tác giả để chứng nhận implementation giống 100% |
| Tái lập số liệu paper | Đo năm metric trên đúng dữ liệu và protocol; báo cáo chênh lệch | Không hứa trước PSNR/SSIM sẽ trùng tác giả |
| Tính đúng của resume | So sánh training liên tục và dừng/khởi động lại trong môi trường cố định | Đổi GPU, driver hoặc backend không được cam kết giống từng bit |

Mục tiêu nghiên cứu là đạt kết quả tương tự paper và giải thích những sai khác có căn cứ. Một run có kết quả thấp hơn paper vẫn phải được lưu và báo cáo; không xóa hoặc lựa chọn kết quả chỉ vì chúng không thuận lợi.

### 1.3. Ý nghĩa chính xác của dừng linh hoạt

Người dùng có thể **gửi yêu cầu dừng bất kỳ lúc nào**. Trainer dừng ở mốc an toàn sau một optimizer update hoàn chỉnh, ghi checkpoint thành công rồi giải phóng GPU. Không cần định trước số epoch của từng phiên.

Nếu process bị kill cưỡng chế hoặc máy mất điện, chỉ phục hồi được checkpoint đã hoàn tất gần nhất. Những bước chưa lưu phải tính lại từ trạng thái đã rollback đầy đủ. Không cam kết chụp lại computation graph đang thực thi hoặc lưu trạng thái sau khi GPU đã bị thu hồi.

<a id="s02"></a>

## 2. Recipe, thông số paper và quyết định tái lập

### 2.1. Nguồn khoa học

Paper: **DiCoNAT: Compact Two-Stage Single-Image Motion Deblurring with Rotated-View Feature Fusion and Decoder-Side Dilated Neighborhood Attention**, Minyoung Lee và Ho Sub Lee, *Electronics* 2026, 15, 5346, DOI **10.3390/electronics15225346**. Tài liệu nguồn là bản PDF 25 trang đã được đối chiếu trong cuộc trao đổi. [P1]

Quy ước truy vết:

| Nhãn | Ý nghĩa |
|---|---|
| `PAPER_SPECIFIED` | Có thông tin trực tiếp trong paper; ghi section/table/equation/page |
| `REFERENCE_DERIVED` | Lấy từ công trình hoặc code nền tảng; lưu URL, phiên bản/commit, lý do áp dụng |
| `PROJECT_DECISION` | Quyết định về tổ chức phần mềm/vận hành của dự án |
| `ASSUMED` | Lựa chọn triển khai cho chi tiết paper chưa quy định đầy đủ |
| `SOURCE_CONFLICT` | Các phần của nguồn chưa thống nhất; phải ghi hai mô tả và quyết định giải quyết có nguồn/giả định |
| `DERIVED` | Kết quả shape, số tham số hoặc hệ quả tính toán từ cấu hình đã khóa |

Các nhãn là metadata của quyết định, không phải các lớp trong model. Một bản tái triển khai độc lập được phép có `ASSUMED` đã được ghi nhận rõ; không được gọi các giả định đó là thiết kế gốc được tác giả xác nhận.

### 2.2. Kiến trúc đã xác định

- Hai restoration stages nối tiếp, cùng topology nhưng **tham số độc lập**.
- Trong một stage, ảnh hướng gốc và ảnh xoay 90° dùng chung một encoder và chung một decoder.
- Native và rotated branches vẫn có các lượt forward riêng; chia sẻ weights không có nghĩa chỉ tính một lần.
- Đặc trưng bottleneck của nhánh xoay được inverse-rotate, sau đó cộng với bottleneck của nhánh gốc.
- Decoder nhánh xoay nhận bottleneck chung đã được xoay về hệ tọa độ của nhánh đó.
- Skip features thuộc nhánh tương ứng; các residual ảnh được đưa về cùng hướng trước khi cộng với input stage.
- Encoder dùng convolutional residual blocks; decoder dùng DiNAT.
- Loss chỉ supervise output cuối cùng của cascade.
- Quarter-turn rotation là phép hoán vị chỉ số, không nội suy. [P1] (Sections 3.1–3.5, Figures 1–2, Equations 1–23)

Encoder có ba levels. Hai phép downsampling là convolution kernel 3×3, stride 2, padding 1. Deepest encoder feature có 128 channels tại H/4×W/4 khi H,W chia hết cho 4. Convolution dùng zero padding theo mô tả kiến trúc; reflection padding bottom/right ở mục evaluation là một thao tác bên ngoài model. [P1] (Section 3.3, p.6; Section 3.6.3, p.10)

Thông số decoder đọc từ sâu đến nông:

| Level | Resolution | Channels | Attention blocks | Heads | Head dimension | Local dilation | Dilated dilation |
|---|---|---:|---:|---:|---:|---:|---:|
| Deep | H/4 × W/4 | 128 | 8 | 8 | 16 | 1 | 9 |
| Middle | H/2 × W/2 | 64 | 6 | 4 | 16 | 1 | 18 |
| Shallow | H × W | 32 | 4 | 2 | 16 | 1 | 36 |

Neighborhood có 3 × 3 điểm lấy mẫu, local/dilated blocks xen kẽ. DMFN có expansion factor 1: pointwise C→2C, depthwise 3×3, chia thành hai nhóm C channels, nhân element-wise và projection C→C. Thứ tự level phải được lưu bằng tên; tránh đảo nhầm tuple deep-to-shallow với thứ tự encoder. [P1] (Section 3.4, Table A1, pp.8–9,21)

Theo Eq.19–22, hai residual sub-block được diễn tả bằng `z_tilde = z + A_delta(LN(z)) * G(LN(z))` rồi `z_out = z_tilde + DMFN(LN(z_tilde))`. Dấu * ở đây là nhân element-wise. Gate G dùng global average pooling → Conv1D → sigmoid; kernel Conv1D còn phải chốt tại A03. Thứ tự này được chọn có ghi nhận mâu thuẫn Figure 2 tại A02. [P1] (Equations 19–22, p.8)

### 2.3. Protocol training và evaluation

| Trường | Giá trị |
|---|---|
| GoPro train / test | 2103 / 1111 cặp ảnh |
| HIDE test | 2025 cặp ảnh; đánh giá cross-dataset |
| Total epochs | 3000 |
| Batch size | 4 |
| Crop size | 256 × 256 |
| Drop last | False; batch cuối có 3 mẫu |
| Updates/epoch | 526 |
| Updates/run | 1.578.000 |
| Seed | 100 |
| Precision | FP32; AMP disabled |
| Optimizer | Adam |
| Learning rate ban đầu | 1e-4 |
| Adam betas / epsilon / weight decay | (0.9, 0.999) / 1e-8 / 0 |
| LR schedule | Giảm một nửa sau mỗi 500 epochs |
| Loss | Mean pixel L1 + 0.1 × mean complex FFT difference modulus |
| FFT | fft2 trên hai trục không gian, norm=backward |
| Evaluation trong training | Formal đánh giá mỗi 200 epoch theo cấu hình dự án, trên 1111 ảnh GoPro ở độ phân giải gốc, batch 1 |
| Best selection | Mean GoPro PSNR cao nhất; nếu bằng nhau chọn epoch sau |
| HIDE | Dùng checkpoint được chọn trên GoPro; không fine-tune, không chọn lại bằng HIDE |
| Framework tác giả | PyTorch 2.8.0, CUDA 12.8; một RTX 4090 |

Nguồn: [P1] (Sections 3.5–3.6.3, pp.9–10; Section 5, p.20). Không mặc định CUDA 12.8 của paper cho biết toàn bộ driver/compiler/NATTEN build.

### 2.4. Quyết định A01–A09 đã khóa

| ID | Quyết định | Chi tiết triển khai |
|---|---|---|
| A01 | Encoder 6/6/6 ResBlock, channels 32/64/128 | §A.2 và §A.5 |
| A02 | Ưu tiên Eq.19–22, attention + gate trước DMFN; Figure 2 vẽ thứ tự khác | §A.3 |
| A03 | ResBlock, channel gate Conv1D k3, hai LayerNorm độc lập, các projection và bias đã định nghĩa | §A.2–A.3 |
| A04 | Ngữ nghĩa biên và RPB theo NATTEN 0.14.6, local-first, implementation PyTorch thuần | §A.4 |
| A05 | Upsample bằng ConvTranspose2d k4/s2/p1; concat rồi Conv1x1 tuyến tính; đầu ra residual Conv3x3 tuyến tính | §A.2 và §A.5 |
| A06 | Paired random crop, RGB FP32 [0,1], không augmentation, RNG có golden fixtures | §6 |
| A07 | GoPro `blur_gamma` cho train và test | §6 |
| A08 | Chuyển nguyên stack DiNAT và ResBlock tại từng resolution, giữ tổng tham số | §3.1 và §A.6 |
| A09-I | Khởi tạo theo từng loại lớp, thứ tự tạo module cố định | §A.7 |
| A09-E | Torch/CUDA, numerical flags, backend, exact lock và fingerprint | §5, §10, §14 |

§A ghi chi tiết và nguồn của từng lựa chọn. `REFERENCE_DERIVED` xác nhận cấu hình có trong nguồn tham chiếu. `ASSUMED` và `PROJECT_DECISION` ghi các lựa chọn áp dụng cho bản tái lập. Các nhãn này phải xuất hiện trong resolved config/assumption log và báo cáo. Số tham số đã tính từ graph là **3.754.105 mỗi stage** và **7.508.210 cho baseline**. Mức độ tương ứng với kết quả của tác giả được đánh giá sau huấn luyện.

<a id="s03"></a>

## 3. Mô hình chính và năm ablation

### 3.1. Ma trận thí nghiệm

| Experiment ID | Mục tiêu | Thay đổi duy nhất so với baseline |
|---|---|---|
| `baseline` | Tái lập DiCoNAT đầy đủ | Không |
| `rotation0` | Giá trị rotated-view processing | angle=0°, vẫn giữ hai branches, sharing và các phép cộng |
| `one_stage` | Giá trị stage thứ hai | stages=1; huấn luyện riêng mô hình một stage |
| `no_bottleneck` | Giá trị bottleneck summation | Mỗi decoder nhận bottleneck của nhánh mình; bỏ fusion ở cả hai stages |
| `attention_swap` | Vai trò vị trí attention | Chuyển nguyên stack tại từng resolution theo §A.6; tổng tham số bằng baseline |
| `no_fft` | Giá trị frequency-domain loss | lambda_fft=0; kiến trúc giữ nguyên |

Mỗi experiment được train riêng từ initialization của chính nó, cùng protocol tham chiếu. Không lấy baseline đã train rồi tắt module để thay cho ablation. Các lần ngắt/resume thuộc cùng một experiment/run, không tạo lại optimizer từ đầu.

### 3.2. Số liệu tham chiếu để đưa vào bảng so sánh

| Experiment / Dataset | PSNR ↑ | SSIM ↑ | MS-SSIM ↑ | VIF ↑ | MSE ↓ | Vị trí nguồn |
|---|---:|---:|---:|---:|---:|---|
| baseline / GoPro | 32.86 | 0.9603 | 0.9765 | 0.5970 | 41.33 | [P1], Table 1/8 |
| baseline / HIDE | 30.66 | 0.9365 | 0.9670 | 0.5328 | 74.58 | [P1], Table 2 |
| rotation0 / GoPro | 31.57 | 0.9495 | 0.9697 | 0.5543 | 57.82 | [P1], Table 8 |
| one_stage / GoPro | 32.09 | 0.9541 | 0.9720 | 0.5751 | 49.60 | [P1], Table 6/8 |
| no_bottleneck / GoPro | 32.78 | 0.9602 | 0.9779 | 0.5959 | 41.95 | [P1], Table 8 |
| attention_swap / GoPro | 31.61 | 0.9503 | 0.9694 | 0.5606 | 55.18 | [P1], Table 7 |
| no_fft / GoPro | 32.03 | 0.9549 | 0.9747 | 0.5731 | 50.16 | [P1], Table 8 |

Lưu các giá trị này trong `references/paper_results.csv`, luôn tách khỏi cột kết quả tự đo. MSE ở thang 0–255 theo paper. Không biến số tham chiếu thành ngưỡng “test phải pass”, không hard-code nó vào evaluator.

### 3.3. Ngân sách và giới hạn diễn giải

Sáu run × 3000 epochs = 18.000 experiment-epochs và 9.468.000 optimizer updates theo batch policy gốc. Chi phí mỗi update không bằng nhau giữa các biến thể; phải benchmark từng cấu hình. Paper không cung cấp đủ training wall time để hứa một số giờ hoàn thành.

Baseline và no_bottleneck chênh 0.08 dB trong paper. Tác giả chỉ báo mean test-set values với seed 100, không có variance/significance test. Không bắt buộc thứ hạng của những chênh lệch nhỏ xuất hiện lại. Nếu mở rộng nhiều seed, lưu thành run riêng và báo mean/std; không gộp chúng vào run seed 100 để gọi là cùng experiment realization. [P1] (Section 5, p.20)

<a id="s04"></a>

## 4. Thiết kế phần mềm và nguyên tắc cấu hình

### 4.1. Các lớp trách nhiệm

| Lớp | Nhận vào | Tạo ra | Không nên chứa |
|---|---|---|---|
| Config/provenance | Experiment, mode, machine, source decisions | Cấu hình đã resolve, hash, hồ sơ môi trường | Tensor computation của model |
| Data | Manifest + dataset roots + sample keys | Paired RGB tensors và metadata | Đường dẫn hard-code theo một máy |
| Model/loss | Tensor + model recipe | Restoration và scalar losses | I/O dataset, CLI, ghi báo cáo |
| Trainer/state | Model, optimizer, data stream, counters | Updates và trạng thái có thể checkpoint | Cách tính metric riêng lẻ |
| Run store | Snapshot + metadata | Checkpoint bất biến, con trỏ latest/best, logs | Quyết định scientific experiment |
| Evaluation/reporting | Checkpoint cố định + dataset/metric protocol | Per-image metrics, aggregate, figures, comparison | Tự chọn checkpoint bằng HIDE |

Dùng một CLI `diconat` trỏ vào package `src/diconat`. Không viết sáu training scripts độc lập cho sáu experiment; chúng dùng chung code, khác cấu hình được kiểm tra bằng schema.

### 4.2. Phân biệt run và attempt

- **Experiment:** một công thức, ví dụ `rotation0`.
- **Run:** một lần khởi tạo và huấn luyện experiment đó, có seed/dataset/model identity cố định.
- **Attempt:** một phiên process sử dụng GPU. Resume tạo attempt mới, vẫn cùng run.
- **Checkpoint:** trạng thái bất biến của run tại một mốc đã commit.
- **Evaluation:** một lần đo một checkpoint trên một dataset bằng một metric protocol.

Một run có thể có hàng trăm attempt. Số attempt không ảnh hưởng epoch hoặc LR schedule. Chuyển máy hợp lệ giữ run_id và thêm lịch sử migration; đổi recipe khoa học tạo run mới có ghi nguồn warm-start nếu có.

### 4.3. Ba chế độ chạy

| Mode | Mục đích | Dữ liệu và ngân sách | Nơi lưu |
|---|---|---|---|
| `smoke` | Kiểm tra kết nối các thành phần, shape, forward/backward | Tập nhỏ, ít updates; không có giá trị tái lập số liệu | `outputs/smoke/` |
| `pilot` | Đo tốc độ, kiểm tra hội tụ và resume trên dữ liệu thực | Ngân sách rút gọn, khai báo rõ subset/epochs | `outputs/pilot/` |
| `formal` | Thí nghiệm chính thức theo recipe đã khóa | Đủ split, 3000 epochs, đúng evaluation | `outputs/formal/` |

Không “đổi nhãn” checkpoint pilot thành formal sau khi đã train với crop/loss/precision khác. Nếu một run formal bị dừng giữa chừng, nó vẫn là formal với status chưa hoàn tất, không phải pilot.

Default cho `smoke`: 1 epoch, 7 GoPro train samples đầu và 2 GoPro test samples đầu theo manifest chuẩn; eval sau epoch đó. Default cho `pilot`: 2 epochs, 128 GoPro train samples đầu và 16 GoPro test samples đầu; eval sau mỗi epoch. Cả hai dùng cùng preprocessing/model/loss với experiment, batch 4 và giữ batch cuối; budget/subset nằm trong resolved config và hash. Smoke/pilot chỉ eval GoPro; bài thử nghiệm thu full epoch, native HIDE, LR và phase dùng fixtures/gates riêng (§14). Formal khóa đủ split và milestone theo §2.3, §12.

<a id="s05"></a>

## 5. Setup Ubuntu server và WSL2

### 5.1. Stack được chọn và nguồn gốc từng phiên bản

**Chính sách:** ưu tiên bám phiên bản được paper xác nhận, sau đó chọn bản phát hành ổn định tương thích Python 3.12 và PyTorch 2.8/cu128, không nâng cấp framework chỉ để dùng thư viện mới nhất. Phiên bản chưa được paper nêu là quyết định kỹ thuật của dự án, không phải thông số tác giả. Không thể chứng minh đây là tổ hợp ổn định nhất trong mọi tổ hợp nếu chưa benchmark và nghiệm thu trên các GPU mục tiêu.

| Thành phần | Phiên bản mặc định để bắt đầu triển khai | Căn cứ / trạng thái |
|---|---|---|
| Hệ điều hành | Ubuntu 24.04 LTS, Linux x86-64; Ubuntu 22.04 LTS nếu server đã dùng | Dự án chọn; cùng target Linux x86-64; không thay OS server đang vận hành |
| Local | WSL2 + Ubuntu 24.04 LTS (hoặc 22.04 đã có) | Dự án chọn; không Python native Windows |
| uv | **0.13.9** | Phiên bản dự án khóa trên cả hai máy; cài theo [U1] |
| Python | **CPython 3.12.16**, không free-threaded | Security release của nhánh 3.12, có bản dựng python-build-standalone [PY1], [PY2]; paper không nêu Python |
| PyTorch | **2.8.0+cu128** | 2.8.0 và CUDA 12.8 theo paper [P1]; chính thức có wheel cu128 [T1] |
| torchvision | **0.23.0+cu128** | Cặp tương ứng với torch 2.8.0/cu128 [T1]; không phải thông số paper |
| Attention | `torch_native_unfused_rpb` | PyTorch eager FP32 theo §A.4; NATTEN 0.14.6 là nguồn ngữ nghĩa, không phải dependency |
| PIQ | **0.8.0** | Paper chỉ định cho MS-SSIM [P1]; release cũ, chưa xác nhận hoạt động với Python 3.12/torch 2.8, bắt buộc test [L1] |
| NumPy | **2.2.6** | Phiên bản dự án khóa cho crop/shuffle PCG64 và CPU fixtures. Paper dùng NumPy 2.3.5 trong kiểm tra rotation ở Appendix A. |
| SciPy | **1.16.3** | Gaussian filters và metric fixtures [L3] |
| Pillow | **11.3.0** | Dự án chọn cho RGB decode và preview; có hỗ trợ Python 3.12 [L4]; audit decoded pixel hashes |
| PyYAML | **6.0.3** | YAML config; dùng safe_load, validate schema [L5] |
| tqdm | **4.67.1** | Hiển thị tiến độ [L6] |
| CSV/JSON | Thư viện chuẩn Python | `csv` và `json` cho history, aggregate và comparison |
| Matplotlib | **3.10.7** | Biểu đồ PNG/SVG, backend Agg không cần display server [L8] |
| TensorBoard | **2.20.0** | Live monitoring qua torch.utils.tensorboard; dependency riêng, không cần TensorFlow [L9] |
| pytest | **8.4.2** | Bộ kiểm thử, nhóm dev [L10] |
| Ruff | **0.14.10** | Lint/format, nhóm dev [L11] |
| setuptools | **80.9.0** | Build backend của package; pin build-system [L12] |
| wheel | **0.45.1** | Build tooling [L13] |
| CUDA Toolkit (nvcc) | 12.8.x, ưu tiên 12.8.1 nếu phải build CUDA extension | Không bắt buộc với binary wheels; lựa chọn dự án, không tự cài driver qua toolkit |
| CUDA libraries/cuDNN/Triton và các dependency gián tiếp | Theo metadata của torch cu128 và resolver, **khóa chính xác trong uv.lock** | Không cài thủ công phiên bản tuỳ ý; ghi versions thực tế |
| NVIDIA driver | Driver production/ổn định hỗ trợ đúng GPU và CUDA 12.8; kiểm tra driver đang có | Không thể chọn chung một số driver cho Windows host/Ubuntu server/GPU chưa xác định; không ép hạ driver. Ghi exact version tại doctor |
| Precision | FP32, AMP disabled | Paper; TF32 off và deterministic policy theo §5.8 |

Recipe dùng CPython 3.12.16. Thay interpreter đòi khóa môi trường mới, nghiệm thu lại và kiểm tra khả năng migration theo §10–11.

Các version pins trên là **candidate recipe cố định** cho giai đoạn setup, không phải lời khẳng định toàn bộ stack đã chạy thử hoặc đã được audit bảo mật. Kiểm tra lại release notes/advisories và metadata khi triển khai; nếu cần đổi một pin, ghi lý do và lập environment ID mới. Không tự ý đổi torch, PIQ hoặc math semantics để vượt qua lỗi. Dependency bắc cầu (nvidia-*, triton, protobuf, grpcio, contourpy, v.v.) được solver lựa chọn theo metadata và khóa chính xác trong `uv.lock`, không đoán pin thủ công thiếu căn cứ. System packages như git, tmux, rsync, driver và thư viện OS dùng bản được distro/admin hỗ trợ, không nằm trong uv.lock; ghi versions thực tế.

### 5.2. Ubuntu server qua SSH

Trên máy điều khiển:

~~~bash
ssh YOUR_USER@YOUR_SERVER
~~~

Trong shell server, sau khi được cấp GPU hợp lệ (nếu cluster dùng scheduler):

~~~bash
uname -m
cat /etc/os-release
ldd --version | head -n 1
nvidia-smi
~~~

Kỳ vọng `x86_64`, Linux tương thích wheel, GPU được cấp nhìn thấy được. Không giả định login node có GPU. Driver do quản trị viên quản lý. Nếu được phép sudo, cài công cụ hệ thống:

~~~bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git tmux rsync
~~~

Không cần thay system Python, cài system pip hoặc Python 3.12 từ apt; uv quản lý CPython của project trong user space. Nếu thiếu sudo, dùng công cụ do administrator cung cấp, không sửa global environment. Backend đã khóa dùng wheel PyTorch và phép toán Torch thuần. Chỉ một backend tương đương được đưa vào theo §5.8 mới có thể cần compiler và CUDA Toolkit; khi đó ghi exact versions và build flags.

### 5.3. Windows host: cài Ubuntu trong WSL2

1. Cài NVIDIA Windows driver phù hợp GPU, hỗ trợ CUDA on WSL.
2. Mở PowerShell Administrator nếu cần cài WSL mới:

~~~powershell
wsl --list --online
wsl --install -d Ubuntu-24.04
wsl --update
wsl --list --verbose
~~~

Dùng tên distro thực tế từ danh sách; nếu đã có Ubuntu 22.04 hoạt động, không cần cài lại. Restart khi Windows yêu cầu. Distro chạy dự án phải có VERSION=2. Ví dụ chuyển WSL1 sang WSL2:

~~~powershell
wsl --set-version Ubuntu-24.04 2
wsl -d Ubuntu-24.04
~~~

Sau đó, **trong shell Ubuntu WSL2**, chạy `nvidia-smi`, kiểm tra x86-64 và làm các bước uv giống server. Driver NVIDIA nằm trên Windows host; không cài NVIDIA Linux display driver trong WSL. Nếu triển khai backend tương đương có extension, chỉ cài Toolkit dành cho WSL, tránh meta-package `cuda`/`cuda-drivers` có thể kéo Linux driver. `nvcc` không cần cho binary wheels. [W1]–[W4], [T4]

### 5.4. Vị trí repo, dataset và output

Ví dụ WSL:

~~~text
/home/YOUR_USER/projects/diconat-reproduction
/home/YOUR_USER/datasets/GOPRO_Large
/home/YOUR_USER/datasets/HIDE
/home/YOUR_USER/experiments/diconat
~~~

Ưu tiên Linux filesystem của WSL, không để training thường xuyên đọc ảnh ở `/mnt/c/...`. Backup sang nơi khác sau khi checkpoint đã commit. [W4]

Server dùng mount được cấp cho dataset và output bền vững. Kiểm tra dung lượng, quyền, atomic rename và vòng đời storage: output phải còn tồn tại khi GPU session kết thúc. Không coi `/tmp` là persistent. Không chép `.venv` qua SSH; mỗi máy tự dựng từ cùng `uv.lock`.

### 5.5. Cài uv và quản lý CPython

Trên **cả hai môi trường Linux**, dùng installer chính thức có version cố định [U1] (có thể tải và kiểm tra script trước khi chạy):

~~~bash
curl -LsSf https://astral.sh/uv/0.13.9/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
uv python install 3.12.16
~~~

Kiểm tra `uv --version` là 0.13.9; nếu uv installer không tìm thấy managed build hoặc bị policy server chặn, dùng approved artifact/mirror hoặc yêu cầu admin cấp môi trường. Không tự chuyển version. Trong repo đã clone:

~~~bash
cd "$HOME/projects/diconat-reproduction"
# Chỉ thực hiện pin khi khởi tạo/cập nhật recipe trên nhánh phát triển:
uv python pin 3.12.16
~~~

Commit `.python-version` (nội dung `3.12.16`) và `pyproject.toml`. uv sẽ tạo `.venv` cho project khi sync; đây là môi trường ảo do uv quản lý, không dùng `python -m venv`, không activate thủ công, không cài bổ sung bằng pip ngoài lock. `uv python install` trên máy thứ hai không cần thay interpreter hệ điều hành. Ghi interpreter build/distribution ID thực tế (patch version không khóa toàn bộ build artifact). [U2]

### 5.6. pyproject.toml và nguồn wheel chính thức

Đây là nội dung `pyproject.toml` ở repository root để dựng project và khóa cả entry point. `torch` và `torchvision` dùng index cu128 chính thức. Các dependency còn lại resolve qua PyPI. uv giới hạn resolution vào Linux x86-64. Phiên bản Python patch lấy từ `.python-version`. [T1], [U3]

~~~toml
[build-system]
requires = ["setuptools==80.9.0", "wheel==0.45.1"]
build-backend = "setuptools.build_meta"

[project]
name = "diconat-reproduction"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
    "torch==2.8.0+cu128",
    "torchvision==0.23.0+cu128",
    "piq==0.8.0",
    "numpy==2.2.6",
    "scipy==1.16.3",
    "Pillow==11.3.0",
    "PyYAML==6.0.3",
    "tqdm==4.67.1",
    "matplotlib==3.10.7",
    "tensorboard==2.20.0",
]

[project.scripts]
diconat = "diconat.cli:main"

[dependency-groups]
dev = ["pytest==8.4.2", "ruff==0.14.10"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.uv]
required-version = "==0.13.9"
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["gpu: requires an NVIDIA CUDA device"]

[tool.ruff]
target-version = "py312"
~~~

Dùng nhóm `dev` cố định trong `pyproject.toml` cho pytest/Ruff và lệnh nghiệm thu. Chạy formal với `uv run --locked ...` từ repository root. `uv.lock` ở root là lock duy nhất có hiệu lực. Một snapshot dependency-only nếu có được lưu để đối chiếu nguồn wheel và exact pins; `uv lock` phải chạy trên root project đã có package metadata và CLI. Dữ liệu, manifests và approval không thuộc dependency lock.

### 5.7. Lock, sync và nghiệm thu trên cả hai máy

**Lần đầu thiết lập repository** (pyproject và package skeleton đã được tạo):

~~~bash
uv lock
uv lock --check
uv sync --locked --managed-python
uv pip check
uv run --locked python -VV
uv run --locked python -c "import torch, torchvision, piq, numpy; from importlib.metadata import version; print({p: version(p) for p in ('torch', 'torchvision', 'piq', 'numpy')}); print(torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.backends.cudnn.version())"
uv run --locked python -m torch.utils.collect_env
~~~

Nếu mới kiểm tra dependencies mà package chưa hoàn thiện, có thể `uv sync --locked --managed-python --no-install-project` rồi chạy `uv run --no-sync python ...` trong giai đoạn bootstrap; formal training không dùng bypass này. Khi có package hoàn chỉnh, dùng `uv sync --locked --managed-python` thông thường để cài editable CLI. Nếu `uv lock` hoặc sync lỗi, xử lý trong nhánh development, không bỏ constraint/override dependency ngầm. Commit `uv.lock` thực do uv sinh; chưa gọi là approved cho đến khi nghiệm thu.

**Máy thứ hai** hoặc khôi phục môi trường cũ:

~~~bash
git clone YOUR_REPOSITORY_URL
cd diconat-reproduction
# Checkout đúng commit của run cần resume (nếu khác commit hiện tại).
uv python install
uv lock --check
uv sync --locked --managed-python
uv pip check
~~~

`--locked` từ chối lock lỗi thời; không dùng `uv lock --upgrade` giữa run. `uv run --locked ...` là cách chạy mọi CLI, pytest, TensorBoard. `uv pip check` chỉ kiểm tra metadata dependency; không chứng minh CUDA operator hoạt động. `uv.lock` + `.python-version` + pyproject là nguồn version duy nhất; không duy trì song song requirements.in, constraints-paper.txt, hay nhiều file requirements tự viết. Có thể export snapshot khi cần công cụ khác, nhưng snapshot không điều khiển cài đặt chính. Lưu hash lock, pyproject, Python pin, uv version, Python build, wheel artifact hashes và môi trường mỗi attempt. Không tự cập nhật uv trong run. [U4]

**Tạo machine config** khi file local chưa tồn tại:

~~~bash
cp -n configs/machines/ubuntu_server.example.yaml configs/machines/ubuntu_server.local.yaml
~~~

WSL dùng `wsl.example.yaml` → `wsl.local.yaml`. Sửa roots/GPU/workers trên máy rồi dùng `uv run --locked diconat doctor --machine configs/machines/ubuntu_server.local.yaml` hoặc WSL tương ứng. Các lệnh diconat phải chờ package được viết.

**Các điều kiện cần kiểm tra riêng:**

| Kiểm tra | Điều kiện pass |
|---|---|
| Python/package | CPython 3.12.16, đúng versions và sources, imports, uv pip check sạch |
| Driver/runtime | nvidia-smi, CUDA usable, GPU capability phù hợp binary wheels, torch.version.cuda là 12.8 |
| Attention | Torch-native FP32 forward/backward trên channels/head, dilation và resolution thật; kiểm tra boundary, scale, RPB, gradient oracle, khả năng GPU và deterministic flags |
| Metrics | PIQ 0.8.0 import và MS-SSIM CPU/GPU, so với fixture độc lập; SSIM3D/VIF/PSNR/MSE đúng paper; không thay PIQ vì API lỗi mà không ghi deviation |
| Resume | A/B real model liên tục vs ngắt, giữa epoch và biên scheduler/eval; xem §14 |
| Reporting | TensorBoard event, CSV đúng phép reduction, PNG/SVG headless, transfer/replay history đúng |
| Storage/time | Full checkpoint, checksum, atomic publication, native-resolution eval và đo thời gian/VRAM |

`nvidia-smi` báo driver và mức CUDA driver hỗ trợ; `torch.version.cuda` báo CUDA build; `nvcc --version` báo compiler (chỉ cần nếu source build). Không yêu cầu ba chuỗi giống nhau. Không khóa driver/cuDNN bằng cách tự chép thư viện. [T4], [E2]

### 5.8. Backend và cờ số học

Backend formal là `torch_native_unfused_rpb` theo §A.4. NATTEN 0.14.6 chỉ xác định semantics đã khóa. Cấu hình này giữ RPB trainable và chạy PyTorch eager với FP32. So output và gradients với oracle, sau đó benchmark batch thật và ảnh native theo §14.5. Nếu backend hiện tại không đạt GPU gate, formal bị chặn. Một implementation tương đương như chia query thành chunks phải có backend identity mới, giữ semantics và phải nghiệm thu lại. Thay số học hoặc ngữ nghĩa attention tạo recipe mới. Image tiling, giảm dilation và AMP nằm ngoài formal recipe.

| Thiết lập | Giá trị |
|---|---|
| `PYTHONHASHSEED` | `100`, trước process start |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8`, trước CUDA initialization |
| `torch.set_float32_matmul_precision` | `"highest"` |
| `torch.backends.cuda.matmul.allow_tf32` | False |
| `torch.backends.cudnn.allow_tf32` | False |
| `torch.backends.cudnn.benchmark` | False |
| `torch.backends.cudnn.deterministic` | True |
| `torch.use_deterministic_algorithms` | True, `warn_only=False` |
| AMP/autocast | Off cả train/eval |
| `torch.compile` / CUDA graphs | Off ở recipe này |
| Model/optimizer precision | FP32; FFT sinh complex64 từ FP32 |
| Model mode | `train()` khi train, `eval()` + inference context khi evaluation |

Thiết lập biến môi trường trước process/CUDA initialization như bảng trên. Sau khi áp dụng, đọc lại flags và ghi vào fingerprint. Dùng `torch.inference_mode()` cho evaluation và phục hồi mode training khi quay lại train. Phần checkpoint phải khôi phục RNG theo §11.3. Cùng seed/lock chưa đủ để xác nhận bitwise parity giữa hai GPU hoặc hai OS.

### 5.9. tmux, SSH, theo dõi và giải phóng GPU

Trên server:

~~~bash
tmux new-session -s diconat
~~~

Trong tmux chạy CLI với `uv run --locked` (không activate). Detach bằng Ctrl+B rồi D. Kết nối lại:

~~~bash
ssh YOUR_USER@YOUR_SERVER
tmux attach-session -t diconat
~~~

Detach chỉ tách terminal, không trả GPU. Muốn trả GPU, gửi stop và chờ checkpoint commit + process exit. tmux không bảo vệ trước reboot, job bị thu hồi hoặc `wsl --shutdown`. TensorBoard chạy độc lập qua SSH tunnel xem §13.8. [E3]

<a id="s06"></a>

## 6. Chuẩn bị GoPro và HIDE

### 6.1. Nguồn dữ liệu

- GoPro: dùng trang dataset của tác giả [D1], chọn **GOPRO_Large** với paired blurry/sharp images. Không cần tải GOPRO_Large_all để tự tạo blur.
- HIDE: theo repository chính thức của Human-Aware Motion Deblurring [D2], lấy bộ test và ground truth tương ứng.

Không gắn URL tải tạm thời vào source code. Lưu URL nguồn, ngày lấy, tên archive, checksum archive nếu có và layout quan sát thực tế trong `data/downloads/registry.json`. HIDE chỉ dùng đánh giá; không đưa HIDE train vào pipeline của dự án này.

GoPro có các phiên bản blurred ảnh với/không gamma correction ở nguồn chính thức. Dataset config khóa `blur_gamma` cho cả train/test; kiểm tra provenance trước khi dùng archive với tên thư mục khác. [D1]

### 6.2. Tổ chức dữ liệu

`data/raw/` là vị trí mặc định hoặc mount/symlink tới archive đã giải nén. Không đổi tên/ghi đè ảnh gốc để phục vụ từng ablation. Máy khác có thể dùng root tuyệt đối khác, nhưng các sample ID, relative paths và nội dung phải khớp manifest.

Không giả định HIDE luôn có cùng cây thư mục sau mọi cách tải. Adapter đọc layout thực tế, tạo mapping blurry/sharp và báo cặp thiếu. Nếu không có mapping HIDE1/HIDE2 đáng tin cậy, vẫn đo aggregate 2025 ảnh; không tự gán subset bằng tên thư mục đoán.

### 6.3. Các manifest phải có

| File | Nội dung |
|---|---|
| `gopro_train.jsonl` | 2103 paired samples của split train |
| `gopro_test.jsonl` | 1111 paired samples của split test |
| `hide_test.jsonl` | 2025 paired samples của split test |
| `manifest_index.json` | Schema, số cặp, checksum từng manifest, dataset version, blur variant và provenance |
| `audit_report.json` | Lỗi cặp thiếu/trùng/sai kích thước/không đọc được; split overlap; kết quả kiểm tra |

Mỗi record gồm `dataset`, `split`, `sample_id`, `sequence_id`, `scene_id` nếu xác minh được, `subset` nếu có, `blur_variant`, `blur_relative_path`, `sharp_relative_path`, `blur_sha256`, `sharp_sha256`, `width`, `height`, `bit_depth`, `decoded_channels`, `decoder`, `decoder_version`, `decode_policy_id`, `scaling_policy_id`. `dataset` là `gopro` hoặc `hide`; `split` là `train` hoặc `test`. `blur_variant` là `blur_gamma` cho GoPro và `hide_original` cho HIDE. Các đường dẫn logic tính từ root split; `configs/data/*.yaml` mô tả cách ánh xạ split đến thư mục tương ứng trong archive. Với layout HIDE không có thư mục split riêng, dùng root test chung chứa hoặc định vị cả hai đường dẫn cặp qua mapping đã audit.

`sample_id = f"{dataset}/{split}/{sharp_relative_path}"`. `sharp_relative_path` là đường dẫn logic tới ảnh sharp từ root split, dùng `/`, giữ nguyên hoa/thường, chuẩn hóa Unicode NFC một lần khi tạo manifest. Reject absolute path, `.`/`..`, thành phần rỗng và `|`, NUL, CR, LF. Không đưa máy, absolute roots hoặc blur variant vào ID. Nếu tên file thực tế khác dạng NFC, thêm `sharp_storage_relative_path` với cách viết chính xác trên filesystem và dùng trường này để đọc ảnh; kiểm tra NFC của nó bằng `sharp_relative_path`. `blur_relative_path` dùng cách viết thực tế để đọc ảnh. Khi đọc manifest, kiểm tra ID khớp công thức, reject mọi ID trùng và dùng nguyên văn ID đã lưu để hash crop. Chuyển máy dùng cùng byte manifest và cùng relative storage paths.

Sắp record theo byte UTF-8 của `sample_id`. Ghi JSONL UTF-8 không BOM, LF, có LF cuối file, một object mỗi dòng, key sort tăng dần và separators `(',', ':')`, Unicode trực tiếp (`ensure_ascii=False`), cấm NaN/Inf. `manifest_index.json` ghi SHA-256 trên **byte thực tế của từng file manifest** và counts. Mỗi bản snapshot trên hai máy phải khớp cùng index và hash đã commit. `prepare-data` audit cấu trúc split, decoded metadata, hash file ảnh, cặp thiếu/trùng/sai kích thước, overlap bằng logical pairing và hashes; kiểm tra RGB và crop eligibility. Dùng chung một bộ manifest đã audit. Trước train/resume, kiểm tra SHA-256 toàn bộ manifests và của từng file ảnh được run dùng. `gopro_train` và `gopro_test` bắt buộc ở cả sáu experiment; `hide_test` bắt buộc cho baseline. File hoặc nội dung lệch làm lệnh từ chối trước bước train/resume; không âm thầm bỏ ảnh.

### 6.4. Decode, crop và augmentation

| Trường | Giá trị | Nguồn |
|---|---|---|
| GoPro split | 2103 train pairs,1111 test pairs | P:DC §3.6.1 |
| Blur variant train/test | **`blur_gamma` cho cả hai** | R:GP tác giả default; A khi áp vào DC vì DC không ghi variant |
| HIDE | 2025 native test pairs; không fine-tune | P:DC |
| Decode | Pillow11.3.0, đọc PNG rồi RGB,8-bit; audit shape/channels hợp lệ | A |
| Channel order | RGB, không BGR | P:evaluationDC; A:train |
| Scale train | uint8→FP32→chia255; NCHW contiguous, range[0,1] | A; phù hợp range evaluation của DC |
| Mean/std normalization | Không; không trừ0.5 | A |
| Gamma transform khi đọc | Không áp thêm; dùng đúng stored values của variant | A |
| Crop | **Paired random crop256×256**, một crop/sample/epoch | P:size256; A:random policy |
| Crop coordinates | top uniform0…H−256, left uniform0…W−256, inclusive; chung blur/sharp | A |
| Ảnh train nhỏ hơn256 | Fail data audit; không tự resize/pad | A |
| Augmentation | **Không horizontal/vertical flip, không random90, không color jitter/noise** | A:DC không mô tả; recipe này chọn không thêm augmentation chưa được xác nhận |
| Validation/test | Native resolution, batch1, không random crop/augmentation | P:DC |

“Không augmentation” là quyết định dự án, **không phải kết luận paper đã train không augmentation**. DeblurDiNAT official có geometric augmentation và trừ0.5; đường cv2 còn đọc BGR. Không nhập nguyên preprocessing ấy chỉ vì DC kế thừa reconstruction block. Đây là một bất định có thể ảnh hưởng chất lượng tái lập và phải xuất hiện trong báo cáo cuối.

`blur_gamma` có cơ sở từ tác giả GoPro: Torch7 default gamma2.2 map sang thư mục `blur_gamma`; PyTorch của tác giả cũng default `blur_gamma`. Không áp gamma2.2 lần nữa. Nếu bộ dữ liệu tải về chỉ có thư mục mang tên `blur`, phải xác minh provenance/hash; không tự cho rằng tên đó tương đương variant đã chốt. Không thử hai variant trên test rồi chọn variant có PSNR cao hơn làm “reproduction chính thức”.

### 6.5. RNG và chuỗi samples

- `epoch_id` là số nguyên 0-based (0…2999), seed và epoch được format decimal ASCII không dấu cộng, không zero-padding. Formal base seed = 100. `protocol_id=diconat_ref_v3_1` chỉ lưu metadata/config; RNG IDs chính là hai literal domain prefixes ở dưới. Không thêm protocol_id vào hai key.
- Cả hai hàm dùng SHA-256 của chính xác UTF-8 bytes của key, không newline/BOM; lấy digest[0:16], diễn giải unsigned little-endian, khởi tạo **`numpy.random.Generator(numpy.random.PCG64(seed128))`** mới. Không dùng PCG64DXSM, global NumPy RNG, Python `hash()`, random.Random, torch.randperm hoặc modulo thủ công thay cho các hàm sau.
- Shuffle key: `diconat-shuffle-v1|100|{epoch_id}`. Gọi `rng.permutation(N)` đúng một lần trên số nguyên N (2103 trong formal), interpret kết quả là index 0-based vào manifest sorted. Không shuffle thêm, không RandomSampler/DataLoader shuffle=True. Batch bằng các đoạn liên tiếp 4 phần tử, batch cuối 3, drop_last=False.
- Crop key: `diconat-crop-v1|100|{epoch_id}|{sample_id}`. Gọi `rng.integers(0,H-256+1,dtype=np.int64,endpoint=False)` trước cho top, rồi `rng.integers(0,W-256+1,dtype=np.int64,endpoint=False)` cho left. Dùng đúng crop cho cả blur và sharp. Không rút thêm random values trong stream này, không thay đổi thứ tự draws. H,W lấy từ paired decoded shape đã audit. Nếu một chiều bằng256 vẫn gọi đúng hàm với high=1. Không random augmentation.
- Cùng sample/epoch trên mọi experiment nhận cùng crop; mọi experiment có cùng shuffle, không phụ thuộc worker, tên run, process, session hay GPU. RNG khởi tạo weights và RNG worker tách biệt. Dataloader ordered output; prefetch không tiến cursor training. Worker seeding dùng stream riêng, không tác động sample transform.
- Checkpoint lưu epoch permutation nguyên vẹn (int64), manifest hash, hai RNG IDs, NumPy version, base seed, epoch_id và next_sample_position tính theo samples đã cập nhật thành công, không tính prefetch. Sau restore, validate permutation và cursor, regenerate từ key để kiểm tra equality, dùng saved permutation/cursor; không bỏ qua batches bằng cách chạy lại forward. Nếu state không khớp, fail strict resume. Epoch finalize/pending eval xử lý theo §11.5; cursor N không tự tăng epoch trước khi finalize đã commit.

Pseudocode tham chiếu ngắn, không phải code training:

```python
import hashlib
import numpy as np

def rng_for(key):
    seed128 = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:16], 'little', signed=False)
    return np.random.Generator(np.random.PCG64(seed128))

def permutation(epoch_id, n, seed=100):
    return rng_for(f'diconat-shuffle-v1|{seed}|{epoch_id}').permutation(n).astype(np.int64, copy=False)

def crop(epoch_id, sample_id, h, w, seed=100):
    r = rng_for(f'diconat-crop-v1|{seed}|{epoch_id}|{sample_id}')
    top = int(r.integers(0, h-256+1, dtype=np.int64, endpoint=False))
    left = int(r.integers(0, w-256+1, dtype=np.int64, endpoint=False))
    return top, left
```

Danh sách đầu vào RNG là manifest đã sắp theo §6.3. Mỗi epoch formal có 2103 mẫu và 526 updates, trong đó batch cuối có 3 mẫu. Crop và shuffle dùng NumPy 2.2.6. Worker seeding và initialization là stream riêng. Rotation trong model và FFT trong loss được tính online. Trước nghiệm thu, `tests/test_data_resume.py` sinh và xác minh fixtures `audit/rng_seed_vectors_v3_1.json` gồm key, digest, seed128, permutation/crop, versions và input fixture IDs. Dùng test workers 0/4 và restart giữa epoch; thay encoding, algorithm hoặc draw order làm đổi recipe khoa học.

### 6.6. Padding inference

P:DC §3.6.3 — pad **right/bottom reflection** đến bội số4, chạy model, crop lại native H,W trước metrics. Không pad symmetrically, không crop center, không pad riêng lại giữa stage1 và stage2. Reflection pad phải thỏa điều kiện kích thước của PyTorch; input cực nhỏ không thỏa thì báo unsupported, không âm thầm đổi padding mode. Không phải nội suy resize.

Không clamp input trung gian hoặc residual ở stage1/stage2. Clamp cuối chỉ thuộc evaluation. Không self-ensemble/TTA hoặc tiling trong phép đánh giá chính thức nếu chưa có protocol riêng; boundary/tile context có thể làm đổi kết quả.

<a id="s07"></a>

## 7. Cấu trúc repository đầy đủ

Cây dưới đây là cấu trúc cần tạo khi triển khai. Các file đánh dấu “sinh” trong mục 8 chưa có nội dung trước khi chạy công cụ tương ứng. Không tạo placeholder với tên `state.pt` hoặc file kết quả giả.

`outputs/` là output root mặc định để dễ bắt đầu. Machine config có thể trỏ output root tới ổ persistent bên ngoài repository; khi đó giữ nguyên cấu trúc con ở mục 9, không nhân đôi tất cả artifacts.

~~~text
diconat-reproduction/
  README.md
  DICONAT_REPRODUCTION_PROJECT_SPEC.md
  pyproject.toml
  uv.lock
  .python-version
  .gitignore
  .gitattributes
  LICENSE
  THIRD_PARTY_NOTICES.md
  environment/
    README.md
    approvals/
      README.md
      HOST_ID/EXECUTION_FINGERPRINT/environment_approval.json
    backend_decision.md
    compatibility_matrix.csv
  audit/
    architecture_validation.json
    platform_natten_boundary_result.json
    metrics_fixture_report.json
    rng_seed_vectors_v3_1.json
    platform_upstream_source_manifest.json
  configs/
    base.yaml
    model/
      diconat.yaml
    data/
      gopro.yaml
      hide.yaml
    training/
      paper.yaml
    evaluation/
      paper.yaml
    runtime/
      default.yaml
    experiments/
      baseline.yaml
      rotation0.yaml
      one_stage.yaml
      no_bottleneck.yaml
      attention_swap.yaml
      no_fft.yaml
    modes/
      smoke.yaml
      pilot.yaml
      formal.yaml
    machines/
      ubuntu_server.example.yaml
      wsl.example.yaml
      ubuntu_server.local.yaml
      wsl.local.yaml
  docs/
    setup.md
    architecture.md
    assumptions.md
    protocol.md
    data.md
    resume.md
    operations.md
    results.md
  references/
    paper_results.csv
    source_index.yaml
  third_party/
    README.md
    versions.lock.json
    patches/
      README.md
  src/
    diconat/
      __init__.py
      cli.py
      config.py
      provenance.py
      data/
        __init__.py
        manifest.py
        dataset.py
        sampler.py
        transforms.py
      models/
        __init__.py
        network.py
        stage.py
        encoder.py
        decoder.py
        resblock.py
        dinat.py
        attention.py
        attention_reference.py
      losses/
        __init__.py
        restoration.py
      engine/
        __init__.py
        state.py
        trainer.py
        history.py
        checkpoint.py
        run_store.py
        control.py
      evaluation/
        __init__.py
        metrics.py
        runner.py
      reporting/
        __init__.py
        aggregate.py
        curves.py
        figures.py
      tools/
        __init__.py
        doctor.py
        inspect_model.py
        export_model.py
        prepare_data.py
        init_workspace.py
        benchmark.py
        transfer.py
  tests/
    conftest.py
    test_rotation_and_stage.py
    test_attention.py
    test_model_and_loss.py
    test_metrics.py
    test_data_resume.py
    test_training_resume.py
    test_protocol_boundaries.py
    test_checkpoint_commit.py
    test_transfer_and_config.py
    test_reporting_history.py
  data/
    README.md
    downloads/
      registry.json
      .gitkeep
    manifests/
      gopro_train.jsonl
      gopro_test.jsonl
      hide_test.jsonl
      manifest_index.json
      audit_report.json
      .gitkeep
    raw/
      .gitkeep
    cache/
      .gitkeep
  outputs/
    README.md
    smoke/
      .gitkeep
    pilot/
      .gitkeep
    formal/
      .gitkeep
    checks/
      .gitkeep
    benchmarks/
      .gitkeep
    comparisons/
      .gitkeep
    exports/
      .gitkeep
    transfers/
      incoming/
        .gitkeep
      outgoing/
        .gitkeep
~~~

<a id="s08"></a>

## 8. Nhiệm vụ và nội dung của từng file

Đường dẫn trong các bảng là tương đối từ repository root. File `.local.yaml` do người vận hành điền; artifacts và lock sinh tự động phải có bằng chứng tạo thật. Mọi `__init__.py` chỉ tổ chức package/API, không có side effect khởi tạo GPU.

### 8.1. File ở gốc repository

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `README.md` | Viết khi triển khai | Giới thiệu mục tiêu, phạm vi, quickstart cho server/WSL, liên kết tài liệu, sáu experiment và trạng thái nghiệm thu. Không tuyên bố đã khớp paper khi chưa có kết quả. |
| `DICONAT_REPRODUCTION_PROJECT_SPEC.md` | Viết khi triển khai | Bản đặc tả này đặt trong repo; lưu phiên bản và mọi thay đổi yêu cầu. |
| `pyproject.toml` | Viết khi triển khai | Nguồn khai báo Python 3.12, exact pins, source index cu128 và PyPI, build system, uv version, console entry point diconat→diconat.cli:main, dependency groups, pytest/Ruff. Không nhúng đường dẫn máy. |
| `uv.lock` | Sinh bằng uv lock, commit | Nguồn khóa dependency đầy đủ bao gồm transitive versions, sources và artifact hashes do uv giải quyết; formal chỉ dùng lock đã nghiệm thu. Không tạo giả. |
| `.python-version` | Viết lúc khởi tạo | `3.12.16`; yêu cầu dùng managed CPython đúng patch; commit cùng pyproject/lock. |
| `.gitignore` | Viết khi triển khai | Bỏ raw data, checkpoints, outputs sinh ra, .venv, local machine configs, caches và secrets; giữ README/.gitkeep cần thiết. |
| `.gitattributes` | Viết khi triển khai | Thống nhất LF/UTF-8 cho source/config/shell giữa Windows Git và Linux; không thêm LFS cho dataset mặc định. |
| `LICENSE` | Thêm khi chủ repo công bố giấy phép | File theo quyết định công bố mã nguồn, ngoài các điều kiện chạy/nghiệm thu. Giữ thông báo và giấy phép của mã bên thứ ba thực sự được dùng. |
| `THIRD_PARTY_NOTICES.md` | Viết khi triển khai | Nguồn, giấy phép, commit và phần code kế thừa từ các dự án khác; tách code tự viết khỏi code được mang vào. |

### 8.2. Environment và phiên bản

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `environment/README.md` | Viết khi triển khai | Thứ tự uv setup/sync, bootstrap vs approved environment, driver/Toolkit/WSL, chính sách cập nhật pin và fallback có kiểm soát. |
| `environment/approvals/README.md` | Viết khi triển khai | Quy tắc duyệt hash của `uv.lock`, Python build, source artifact, mapping approval tới backend/GPU và test reports. Không là nguồn dependency song song. |
| `environment/approvals/HOST_ID/EXECUTION_FINGERPRINT/environment_approval.json` | Do G8 sinh sau nghiệm thu | Approval manifest theo §10.5: environment ID, sha256 của uv.lock/pyproject/.python-version, uv/interpreter build, artifact hashes, torch/CUDA/cuDNN/Torch-native backend, numerical flags, OS/GPU/driver, report IDs, thời điểm và trạng thái pass. Không tạo approval giả. |
| `environment/backend_decision.md` | Viết và cập nhật | Torch-native RPB theo §A.4; ghi operator semantics, oracle, GPU gates, limitations và mọi artifact tương đương đã nghiệm thu. |
| `environment/compatibility_matrix.csv` | Sinh sau kiểm tra | Mỗi dòng stack+GPU+OS và trạng thái dependency import, forward/gradient, metrics, reporting, strict-resume; đường dẫn test report. |

`uv.lock` là lock chính thức duy nhất của project. Bản snapshot/hash ở run và approval dùng để audit, không khai báo một bộ dependencies độc lập. Không commit `.venv`, cache uv hoặc wheel lớn không cần thiết.

### 8.3. Cấu hình dự án

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `configs/base.yaml` | Viết khi triển khai | Schema version, giá trị chung, naming policy; chứa defaults đã được phép chứ không lấp các khoảng trống khoa học. |
| `configs/model/diconat.yaml` | Viết sau audit | Stage count, shared paths, channels, block counts, heads, dilations, gate/DMFN/LN, rotation, init và source decision IDs. |
| `configs/data/gopro.yaml` | Viết khi triển khai | Manifest IDs, train/test names, blur variant, crop/scaling/augmentation recipe; không chứa absolute root. |
| `configs/data/hide.yaml` | Viết khi triển khai | Manifest test, mapping subset đã xác minh, full-resolution evaluation; không có HIDE training. |
| `configs/training/paper.yaml` | Viết khi triển khai | 3000 epochs, batch4, Adam, StepLR, seed100, FP32/AMP off, final-stage supervision, không drop batch cuối. |
| `configs/evaluation/paper.yaml` | Viết khi triển khai | Năm metrics, từng tham số, padding/clipping, native resolution, batch1, mean-per-image, tie chọn epoch sau. |
| `configs/runtime/default.yaml` | Viết khi triển khai | Autosave cadence, session deadline, checkpoint retention, event/log policy, TensorBoard cadence, history flush/curve refresh; không sửa learning recipe; formal bắt buộc ghi đủ step losses và epoch/eval history. |
| `configs/experiments/baseline.yaml` | Viết khi triển khai | Gắn model/data/training/evaluation chuẩn, lambda_fft=0.1; baseline identity. |
| `configs/experiments/rotation0.yaml` | Viết khi triển khai | Kế thừa baseline, override angle=0; schema xác nhận vẫn hai branches. |
| `configs/experiments/one_stage.yaml` | Viết khi triển khai | Kế thừa baseline, stages=1; không load stage1 từ baseline đã train để thay khởi tạo. |
| `configs/experiments/no_bottleneck.yaml` | Viết khi triển khai | Kế thừa baseline, bottleneck_fusion=none cho cả hai stages; các fusion/residual khác không đổi. |
| `configs/experiments/attention_swap.yaml` | Viết khi triển khai | Encoder DiNAT/decoder ResBlock và mapping §A.6; lưu decision ID A08. |
| `configs/experiments/no_fft.yaml` | Viết khi triển khai | Kế thừa baseline, lambda_fft=0; model và evaluator giữ nguyên. |
| `configs/modes/smoke.yaml` | Viết khi triển khai | Giới hạn sample/updates và evaluation nhỏ để kiểm tra; đặt mode=smoke không thể export thành kết quả formal. |
| `configs/modes/pilot.yaml` | Viết khi triển khai | Ngân sách chạy thử và tiêu chí stop; lưu chính xác các override so với paper. |
| `configs/modes/formal.yaml` | Viết khi triển khai | Khóa protocol đầy đủ; không cho max_total_steps âm thầm cắt run hoặc test subset thay full split. |
| `configs/machines/ubuntu_server.example.yaml` | Viết khi triển khai | Mẫu cấu hình server: data roots, output root, CUDA device, workers, scratch/cache, persistent-storage thông tin. |
| `configs/machines/wsl.example.yaml` | Viết khi triển khai | Mẫu WSL dùng đường dẫn Linux; cùng schema với server, không chứa Python path Windows. |
| `configs/machines/ubuntu_server.local.yaml` | Người dùng tạo, không commit | Thông tin thật của server, copy từ example rồi thay đường dẫn/GPU/workers; không chứa SSH private key. |
| `configs/machines/wsl.local.yaml` | Người dùng tạo, không commit | Thông tin thật của máy WSL; nơi thay vài trường khi chuyển máy. |

### 8.4. Tài liệu và tham chiếu

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `docs/setup.md` | Viết khi triển khai | Setup thật đã kiểm chứng, commands, environment IDs; cập nhật những chỗ khác so với spec ban đầu. |
| `docs/architecture.md` | Viết sau model audit | Layer graph, shape của từng level, alias weights giữa branches, independent stages, attention equations và padding. |
| `docs/assumptions.md` | Viết và cập nhật | A01–A09 và quyết định bổ sung: trạng thái, giá trị chọn, evidence, ảnh hưởng, người/ngày chốt. |
| `docs/protocol.md` | Viết khi triển khai | Định nghĩa epoch/update, LR order, best tie, GoPro selection/HIDE held-out, metric semantics. |
| `docs/data.md` | Viết khi triển khai | Nguồn tải, layout thực tế của archive, pair mapping, manifests, blur variant và audit. |
| `docs/resume.md` | Viết khi triển khai | Checkpoint schema, phase state machine, stop/crash semantics, strict/migrated, transfer workflow. |
| `docs/operations.md` | Viết khi triển khai | Lệnh dùng hằng ngày, tmux, stop, resume, backup, retention, đọc log, phục hồi checkpoint. |
| `docs/results.md` | Sinh/cập nhật từ kết quả | Liên kết reports thực tế, run IDs, gaps với paper và limitations; không chép số paper làm số tự đo. |
| `references/paper_results.csv` | Viết từ nguồn đã đối chiếu | Bảy dòng tham chiếu mục 3.2, năm metrics, dataset, table/page và source URL. |
| `references/source_index.yaml` | Viết khi triển khai | Paper, datasets, nền tảng kế thừa, official docs, ngày truy cập và checksums tài liệu nếu giữ local. |
| `third_party/README.md` | Viết khi triển khai | Chính sách lấy code bên ngoài, license, pin commit; tránh copy âm thầm. |
| `third_party/versions.lock.json` | Sinh khi có dependency source | Repo URL, commit, submodule commits và hashes của patch đã dùng. |
| `third_party/patches/README.md` | Viết khi triển khai | Mỗi patch có lý do, version đích và test; chỉ thêm file .patch khi có thay đổi thật. |

### 8.5. Các file điều phối package

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/__init__.py` | Viết khi triển khai | Package version; không khởi tạo CUDA hoặc model khi import. |
| `src/diconat/cli.py` | Viết khi triển khai | Parse các subcommand trong mục 13, gọi modules; không chứa vòng lặp train hoặc metric formulas. |
| `src/diconat/config.py` | Viết khi triển khai | Load YAML an toàn, resolve inheritance, validate keys/types, tạo scientific/execution config hashes; từ chối unknown keys. |
| `src/diconat/provenance.py` | Viết khi triển khai | Thu thập code identity, config/data/environment hashes, package/build info, GPU flags và quyết định assumptions. |

### 8.6. Data pipeline

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/data/__init__.py` | Viết khi triển khai | Export công khai các data objects; không đọc dataset khi import. |
| `src/diconat/data/manifest.py` | Viết khi triển khai | Schema JSONL, stable ordering/IDs, hash và kiểm tra split/pairs; tách logical identity khỏi absolute root. |
| `src/diconat/data/dataset.py` | Viết khi triển khai | Đọc paired image theo manifest, xác nhận shape/RGB, trả tensor và sample metadata; tách train/eval transforms. |
| `src/diconat/data/sampler.py` | Viết khi triển khai | Hoán vị epoch, batching/drop_last=False, hỗ trợ resume từ committed cursor; sampler không tự nhận prefetch là đã train. |
| `src/diconat/data/transforms.py` | Viết khi triển khai | Paired crop/scaling/augmentation với seed key ổn định; không tiêu thụ global worker RNG cho transform. |

### 8.7. Model

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/models/__init__.py` | Viết khi triển khai | Export model factory và tên model; không load checkpoint tự động. |
| `src/diconat/models/network.py` | Viết khi triển khai | Cascade stages, final output, factory sáu experiment; không tự chia sẻ weights giữa stages. |
| `src/diconat/models/stage.py` | Viết khi triển khai | Native/rotated flow, cùng instance encoder/decoder giữa branches, inverse alignment, bottleneck switch và image residual sums. |
| `src/diconat/models/encoder.py` | Viết sau A01/A05 | Ba levels, ResBlocks và hai conv downsampling 3×3/stride2/padding1; trả branch-specific skips/bottleneck128; encoder attention variant theo config. |
| `src/diconat/models/decoder.py` | Viết sau audit | Deep-to-shallow reconstruction, skip concatenation/projection, upsampling và residual image projection; block allocation có cấu hình. |
| `src/diconat/models/resblock.py` | Viết sau audit | Định nghĩa convolutional residual block với activation/bias/padding/init đã ghi nhận; không đoán depth ở đây. |
| `src/diconat/models/dinat.py` | Viết sau A02/A03 | LN, channel gate, attention residual và DMFN residual; thứ tự theo decision; local/dilated alternation. |
| `src/diconat/models/attention.py` | Viết sau A04 | Một interface attention thống nhất; adapter tới backend đã duyệt, kiểm tra shape/dtype/dilation, không silent fallback. |
| `src/diconat/models/attention_reference.py` | Viết khi kiểm tra operator | Oracle nhỏ bằng phép toán PyTorch để đối chiếu neighborhood indexing/scale/softmax/output/gradient; giới hạn kích thước dùng cho test. |

### 8.8. Loss

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/losses/__init__.py` | Viết khi triển khai | Export restoration objective. |
| `src/diconat/losses/restoration.py` | Viết khi triển khai | Pixel L1 và complex FFT difference modulus, reduction mean trên B,C,H,W, norm=backward, lambda config; trả riêng loss components để log. |

### 8.9. Trainer và checkpoint

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/engine/__init__.py` | Viết khi triển khai | Export các entrypoints training/resume. |
| `src/diconat/engine/state.py` | Viết khi triển khai | Định nghĩa các counters/phase/checkpoint schema; validate state invariants và epoch cuối. |
| `src/diconat/engine/trainer.py` | Viết khi triển khai | Optimizer updates, scheduler đúng ranh giới, committed cursor, stop request, evaluation scheduling; không ghi checkpoint pickle trực tiếp. |
| `src/diconat/engine/history.py` | Viết khi triển khai | Ghi step/epoch events và sample-weighted loss sums, LR, timing, memory; lưu partial epoch accumulator, committed history frontier và ancestry để replay/transfer không nhân đôi; TensorBoard chỉ là live mirror. |
| `src/diconat/engine/checkpoint.py` | Viết khi triển khai | Capture/load model/Adam/scheduler/RNG/data/phase, schema compatibility, CPU snapshot; restore RNG đúng thời điểm. |
| `src/diconat/engine/run_store.py` | Viết khi triển khai | Run layout, một writer local, immutable checkpoint commits, latest/best pointers, retention, artifact manifests và durable writes. |
| `src/diconat/engine/control.py` | Viết khi triển khai | Ctrl+C/SIGTERM chỉ đặt stop flag, STOP_REQUEST.json, time budget/grace estimate, stop khi eval; không save tensor trong handler. |

### 8.10. Evaluation và reporting

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/evaluation/__init__.py` | Viết khi triển khai | Export evaluator và metric protocol. |
| `src/diconat/evaluation/metrics.py` | Viết khi triển khai | Năm metric theo mục 12; SSIM 3D riêng, PIQ MS-SSIM wrapper, MSE scaling, VIF quantization/luminance đúng thứ tự. |
| `src/diconat/evaluation/runner.py` | Viết khi triển khai | Load checkpoint cố định, eval/no_grad, pad/crop/clamp native resolution, per-image records, aggregate, incomplete eval handling, không ảnh hưởng training RNG. |
| `src/diconat/reporting/__init__.py` | Viết khi triển khai | Export functions tạo reports. |
| `src/diconat/reporting/aggregate.py` | Viết khi triển khai | Ghép final summaries theo run IDs, kiểm tra protocol tương thích, delta với paper/baseline, và xuất CSV/Markdown; sử dụng canonical history của curves.py cho phân tích hội tụ. |
| `src/diconat/reporting/curves.py` | Viết khi triển khai | Tái dựng canonical history từ checkpoint ancestry/committed logs; xuất epoch_history.csv, evaluation_history.csv và plot data; loại rollback, duplicate, partial eval, xác minh 526 updates/2103 samples; chuẩn bị per-run và six-run series. |
| `src/diconat/reporting/figures.py` | Viết khi triển khai | Matplotlib Agg, xuất PNG/SVG cho loss/LR/năm metrics/best PSNR/speed/VRAM/time và so sánh sáu run; đọc canonical data từ curves.py. Paired crop panels theo sample IDs/ROI cố định; không chọn riêng ROI có lợi cho từng model. |

### 8.11. Công cụ vận hành

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `src/diconat/tools/__init__.py` | Viết khi triển khai | Export các công cụ phục vụ CLI. |
| `src/diconat/tools/doctor.py` | Viết khi triển khai | Kiểm tra environment, GPU backend, forward/backward, flags, storage writable và lock; xuất report có trạng thái từng mục. |
| `src/diconat/tools/inspect_model.py` | Viết khi triển khai | Phục vụ inspect-model: dựng model từ recipe, xuất layer/shape/parameter audit, kiểm tra sharing/independence và liệt kê source decision IDs. |
| `src/diconat/tools/export_model.py` | Viết khi triển khai | Phục vụ export: xuất weights inference, model config, assumptions, metrics, manifest và hashes từ checkpoint đã xác minh; không thay thế full-state transfer. |
| `src/diconat/tools/prepare_data.py` | Viết khi triển khai | Inspect archive layout, tạo/audit manifests, không tự biến đổi nội dung ảnh gốc. |
| `src/diconat/tools/init_workspace.py` | Viết khi triển khai | Tạo cây output/data/cache và copy machine template khi chưa tồn tại; không ghi đè file người dùng hoặc tạo checkpoint giả. |
| `src/diconat/tools/benchmark.py` | Viết khi triển khai | Warm-up, đo compute và end-to-end step time/VRAM, eval/checkpoint time; training benchmark dùng run tạm riêng không sửa formal run. |
| `src/diconat/tools/transfer.py` | Viết khi triển khai | Export/import bundle đã commit, hashes, environment compatibility và migration history; không copy lock sống. |

### 8.12. Kiểm thử

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `tests/conftest.py` | Viết khi triển khai | Fixtures nhỏ có định danh, temporary run roots, GPU markers; không tải dataset lớn tự động. |
| `tests/test_rotation_and_stage.py` | Viết khi triển khai | Round-trip rotations trên ảnh chữ nhật, weight sharing trong stage và independence giữa stages, controls 0°/no-fusion đúng đường đi. |
| `tests/test_attention.py` | Viết khi triển khai | Oracle/backend forward và gradients; boundary/dilation/dtype; repeated-run determinism. |
| `tests/test_model_and_loss.py` | Viết khi triển khai | Shape toàn model, gradients đến cả hai stages, loss FFT complex khác magnitude-spectrum, lambda=0 đúng. |
| `tests/test_metrics.py` | Viết khi triển khai | Metric fixtures, clipping, SSIM3D, VIF rounding, MSE scale, mean per-image; chống thay metric bằng hàm mặc định. |
| `tests/test_data_resume.py` | Viết khi triển khai | Golden ID NFC/UTF-8, reject ID trùng và byte/hash sai; permutation/crops không đổi sau restart, prefetch/worker counts, paired transform, batch cuối 3 mẫu. |
| `tests/test_training_resume.py` | Viết khi triển khai | Hai process A/B continuous vs resumed trên model/backend thật; so sánh states/loss/output; nhiều điểm ngắt. |
| `tests/test_protocol_boundaries.py` | Viết khi triển khai | Epoch finalize, LR milestone, eval pending, tie kể cả PSNR `+∞`, `completed_invalid`, resume sau commit, HIDE khi thiếu best và thiếu 15 mốc hợp lệ. Dùng fixture giảm ngân sách, giữ formal config bất biến. |
| `tests/test_checkpoint_commit.py` | Viết khi triển khai | Fault injection trước/sau publish pointer, crash giữa commit state sau evaluation và cập nhật best pointer, checksum hỏng, retention giữ protected checkpoints, lock local. |
| `tests/test_transfer_and_config.py` | Viết khi triển khai | Export/import, strict/migrated classification, data/config mismatch rejection, absolute roots không đổi scientific hash, đủ history sau chuyển máy; fingerprint canonicalization, rejection approval sai hoặc thiếu, snapshots run/attempt được bảo toàn. |
| `tests/test_reporting_history.py` | Viết khi triển khai | Fixture batch cuối 3 mẫu, partial epoch resume, crash/rollback/replay, duplicate eval, tie best, transfer, missing log, đủ và thiếu 15 mốc GoPro. Verify canonical CSV, PNG/SVG và đường cong 6 models; marker/gap của invalid, reference line paper có nhãn riêng. |

### 8.13. Thư mục dữ liệu và output trong repo

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `data/README.md` | Viết khi triển khai | Chỉ dẫn raw/downloads/manifests/cache, nguồn chính thức và đường dẫn ngoài repo. |
| `data/downloads/registry.json` | Sinh khi lấy dữ liệu | Nguồn/archive/checksum/layout quan sát; không chứa file ảnh. |
| `data/manifests/gopro_train.jsonl` | Sinh bằng prepare-data | Manifest 2103 cặp train đã audit; schema mục 6. |
| `data/manifests/gopro_test.jsonl` | Sinh bằng prepare-data | Manifest 1111 cặp test. |
| `data/manifests/hide_test.jsonl` | Sinh bằng prepare-data | Manifest 2025 cặp HIDE test. |
| `data/manifests/manifest_index.json` | Sinh bằng prepare-data | Danh tính các manifests, version, blur choice, số cặp và hashes. |
| `data/manifests/audit_report.json` | Sinh bằng prepare-data | Báo cáo đầy đủ trước khi cho phép formal run. |
| `outputs/README.md` | Viết khi triển khai | Quy tắc smoke/pilot/formal, run layout và dữ liệu không commit vào Git. |

### 8.14. Placeholder giữ thư mục rỗng

| File | Thời điểm/trạng thái | Nội dung và trách nhiệm |
| --- | --- | --- |
| `data/raw/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục data/raw/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `data/downloads/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục data/downloads/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `data/cache/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục data/cache/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `data/manifests/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục data/manifests/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/smoke/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/smoke/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/pilot/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/pilot/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/formal/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/formal/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/checks/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/checks/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/benchmarks/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/benchmarks/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/comparisons/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/comparisons/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/exports/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/exports/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/transfers/incoming/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/transfers/incoming/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |
| `outputs/transfers/outgoing/.gitkeep` | Tạo khi khởi tạo repo | File rỗng giữ thư mục outputs/transfers/outgoing/ trong Git. Không phải dữ liệu/kết quả; .gitignore vẫn loại artifacts sinh ra. |

### 8.15. Vòng đời và bằng chứng artifact

Giai đoạn đặc tả chỉ quy định schema, đường dẫn, chủ thể tạo và điều kiện nghiệm thu. Artifact chưa có hoặc chưa được xác minh là `UNVERIFIED`. Ở giai đoạn triển khai, công cụ sinh artifact thật và ghi kết quả; không dùng file giả để đạt điều kiện formal. Các bảng §8.1–8.14 và §9.3 tiếp tục quy định nội dung chi tiết từng file.

| Artifact | Tạo ở giai đoạn / trách nhiệm | Nghiệm thu |
|---|---|---|
| `.python-version`, `pyproject.toml`, `uv.lock` | Implementer tạo root project theo §5; uv sinh root lock trước sync | `uv lock --check`, exact pins, đúng index/wheel hashes, `uv sync --locked`, package và CLI import được; GPU runtime qua G0 |
| `data/downloads/registry.json`, `data/manifests/*` | `prepare-data` khi đã có archive; một bộ manifest dùng chung | Đúng counts/variant, mapping, IDs theo §6, file hashes, reject corrupt/duplicate/missing |
| `references/paper_results.csv`, `references/source_index.yaml` | Implementer ghi từ §3.2 và §18 | Bảy dòng paper có dataset/table/metric đúng; không ghép vào số tự đo |
| `audit/architecture_validation.json`, `audit/platform_natten_boundary_result.json` | `inspect-model` và `tests/test_attention.py` | Counts/shape/alias/independence và CPU reference checks theo §A, §14 |
| `audit/metrics_fixture_report.json`, `audit/rng_seed_vectors_v3_1.json` | `tests/test_metrics.py`, `tests/test_data_resume.py` | Fixture inputs/hash, actual values, dtype/version, tolerances, expected/status; kiểm chứng §6.5 và §14.5 |
| `audit/platform_upstream_source_manifest.json`, `third_party/versions.lock.json` khi có mã/patch được nhập | Implementer ghi nguồn và commit/hash/license thực sự dùng | Nguồn matches §18; mọi mã nhập có provenance rõ |
| `environment/backend_decision.md`, `environment/compatibility_matrix.csv` | Implementer/doctor cập nhật khi kiểm thử backend trên target | Khớp operator semantics, fingerprint và links tới test results |
| `RUNS_ROOT/checks/`, `RUNS_ROOT/benchmarks/` | `doctor`, `benchmark` và tests tạo báo cáo G0–G8 | Reports có raw data, hashes, fingerprint, status theo §14.5, tách khỏi formal run |
| `environment/approvals/HOST_ID/EXECUTION_FINGERPRINT/environment_approval.json` và snapshots theo run/attempt | G8 tạo approval; CLI kiểm và snapshot khi chạy formal | Đạt G0–G8, match hash/fingerprint; snapshots bất biến theo §10.5 |
| Checkpoint, journal, evaluation, reports, export, transfer | Trainer/evaluator/reporting tạo khi chạy thật; danh mục đầy đủ §9 | Durable commits, counts/validity/lineage đúng, phép kiểm resume/rollback/migration/plot đạt §14 |

<a id="s09"></a>

## 9. Cấu trúc lưu trữ kết quả, checkpoint và báo cáo

### 9.1. Output root

`RUNS_ROOT = paths.output_root`, mặc định `./outputs` tính từ repository root. Run formal có đường dẫn `RUNS_ROOT/formal/<experiment>/<run_id>/`. Mọi CLI dùng cùng resolver và `--run` chỉ trực tiếp vào run directory. Dùng `RUNS_ROOT` này cho cả writes lẫn tìm artifacts. Kết quả từ layout cũ chỉ chuyển qua import kiểm hash và giữ nguyên IDs/provenance.

`RUNS_ROOT` dưới đây là ký hiệu cho `paths.output_root` trong machine config, không bắt buộc là biến môi trường.

~~~text
RUNS_ROOT/
  smoke/
  pilot/
  formal/
  checks/
  benchmarks/
  comparisons/
  exports/
  transfers/
    incoming/
    outgoing/
~~~

| Thư mục | Dùng để lưu | Quy tắc |
|---|---|---|
| `smoke/` | Kết quả kiểm tra nhanh, lỗi shape/loss, vài ảnh | Có thể dọn khi không cần; không dùng cho bảng paper |
| `pilot/` | Kết quả chạy dở có chủ đích, tuning triển khai, kiểm tra hội tụ | Ghi subset/budget/overrides; không nâng thành formal bằng đổi tên |
| `formal/` | Mọi run chính thức, kể cả đang chạy hoặc bị gián đoạn | Status trong run.json cho biết unfinished/finished; không chỉ chứa kết quả thuận lợi |
| `checks/` | Doctor, attention correctness, resume parity, environment acceptance | Gắn config/backend/GPU và code hash |
| `benchmarks/` | Thời gian, GPU memory, checkpoint/eval overhead | Không dùng checkpoint benchmark để nối vào run formal |
| `comparisons/` | So sánh sáu run, bảng CSV/Markdown và plots | Lưu danh sách run/checkpoint IDs nguồn |
| `exports/` | Weights inference và gói kết quả cuối đã chọn | Phân biệt weights-only với full training checkpoint |
| `transfers/incoming/` | Bundle mới chuyển vào, chưa nghiệm thu | Chưa được auto-resume từ file chưa kiểm tra |
| `transfers/outgoing/` | Bundle đã commit để chuyển máy | Hash toàn bộ và thông tin source/destination |

### 9.2. Cấu trúc một run

Ví dụ run_id: `baseline_s100_20261202T090000Z_a1b2c3d4`. Đây chỉ là ví dụ định dạng, không phải một kết quả đã chạy. Timestamp lưu UTC để liên kết logs giữa máy; UI/báo cáo có thể hiển thị giờ địa phương.

~~~text
formal/
  baseline/
    baseline_s100_20261202T090000Z_a1b2c3d4/
      run.json
      config.resolved.yaml
      assumptions.snapshot.json
      manifests/
        manifest_index.json
        gopro_train.jsonl
        gopro_test.jsonl
        hide_test.jsonl
      provenance/
        code.json
        code.patch
        pyproject.toml
        uv.lock
        .python-version
        environment_approval.json
        backend_decision.md
      attempts/
        ATTEMPT_ID/
          attempt.json
          environment.json
          environment_approval.json
          machine.resolved.yaml
          console.log
          events.jsonl
          train_steps.jsonl
          epoch_events.jsonl
          tensorboard/
      history/
        lineage.jsonl
      checkpoints/
        .staging/
        CHECKPOINT_ID/
          state.pt
          manifest.json
          SHA256SUMS
      pointers/
        latest.json
        best_gopro.json
      evaluations/
        gopro/
          EVALUATION_ID/
            evaluation.json
            per_image.csv
            summary.json
            qualitative/
              roi_manifest.json
              panels/
              restored_preview/
        hide/
          EVALUATION_ID/
            evaluation.json
            per_image.csv
            summary.json
            qualitative/
              roi_manifest.json
              panels/
              restored_preview/
      reports/
        curves/
          history_manifest.json
          epoch_history.csv
          evaluation_history.csv
          training_curve.csv
          training_curve.png
          training_curve.svg
          loss_total.png / .svg
          loss_pixel.png / .svg
          loss_fft.png / .svg
          loss_fft_weighted.png / .svg
          learning_rate.png / .svg
          psnr.png / .svg
          ssim.png / .svg
          ms_ssim.png / .svg
          vif.png / .svg
          mse.png / .svg
          best_psnr.png / .svg
          training_speed.png / .svg
          gpu_memory.png / .svg
          training_time.png / .svg
        final_metrics.csv
        reproduction_report.md
      control/
        STOP_REQUEST.json
      locks/
        writer.lock
        owner.json
~~~

`ATTEMPT_ID`, `CHECKPOINT_ID` và `EVALUATION_ID` là tên động do hệ thống tạo, không phải thư mục literal cần tạo trước. Ký hiệu `name.png / .svg` nghĩa là hai file riêng `name.png` và `name.svg`, không phải tên file literal. `STOP_REQUEST.json` chỉ tồn tại khi có yêu cầu dừng chưa được tiêu thụ. `code.patch` chỉ có khi chạy với code chưa commit được cho phép trong smoke/pilot; formal yêu cầu clean commit trong phiên bản đầu.

### 9.3. Nội dung các artifacts trong run

| File/nhóm | Nội dung tối thiểu | Ai ghi |
|---|---|---|
| `run.json` | Schema, run_id, experiment/mode/seed, status, `training_complete`, `protocol_complete`, `protocol_failure_reasons`, scientific hash, provenance digest, latest attempt, parent nếu có | Run store; cập nhật atomically |
| `config.resolved.yaml` | Toàn bộ recipe sau inheritance; không thiếu implicit defaults | Config resolver; bất biến trong run |
| `assumptions.snapshot.json` | Các Axx và quyết định đã áp dụng tại lúc bắt đầu | Provenance; bất biến |
| `manifests/*` | Bản snapshot manifests; cùng hashes với dữ liệu đã audit | Data/provenance |
| `provenance/code.json` | Repo URL nếu có, commit, tree/diff hash và trạng thái dirty | Provenance |
| `provenance/code.patch` | Diff chính xác cho run thử khi cho phép dirty code | Provenance |
| `provenance/pyproject.toml`, `provenance/uv.lock`, `provenance/.python-version` | Snapshot nguyên văn + hashes đúng version dùng lúc tạo run | Provenance |
| `provenance/environment_approval.json` | Snapshot bất biến của approval lúc tạo formal run | Provenance |
| `attempts/ATTEMPT_ID/environment_approval.json` | Snapshot của approval đã xác minh cho attempt hiện tại; gồm attempt đầu tiên và mọi resume/migration của formal run | Provenance |
| `provenance/backend_decision.md` | Lựa chọn attention/backend, kết quả nghiệm thu liên quan | Provenance |
| `attempt.json` | attempt_id, host, start/end, resume source, stop reason, strict/migrated | Control/run store |
| `environment.json` | uv, Python version/build, lock/pyproject/pin hashes, packages, wheel hashes nếu có, torch CUDA, cuDNN, GPU/driver, OS/kernel, attention/backend, flags, approval ID, git commit | Doctor/provenance |
| `machine.resolved.yaml` | Đường dẫn vận hành và workers thật; không chứa credentials | Config |
| `console.log` | Output phục vụ chẩn đoán theo attempt | Logger |
| `events.jsonl` | TRAIN_STARTED, CHECKPOINT_COMMITTED, EVAL_COMPLETE, EVAL_COMPLETED_INVALID, STOPPED, MIGRATED, ERROR và IDs | Trainer/store |
| `train_steps.jsonl` | Mỗi optimizer update: run/attempt, epoch/step, batch size thực, loss pixel/FFT raw/FFT weighted/total, LR dùng cho update, timings và resource samples; append-only | History |
| `epoch_events.jsonl` | Mỗi epoch finalize: sample-weighted sums, counts, LR, timings, peaks, global step, trạng thái; không thay thế nguồn step history | History |
| `tensorboard/` | Event files cho attempt; tránh ghi đè file cũ | Logger |
| `history/lineage.jsonl` | Ledger append-only độc lập với weights: checkpoint ID/parent/sequence, committed history spans và evaluation references; phục hồi theo pointer đã publish, không coi record của checkpoint staging là canonical; giữ khi retention và transfer | History/run store |
| `state.pt` | Full training state tại checkpoint đã commit | Checkpoint module |
| `manifest.json` của checkpoint | ID, parent ID, sequence, step, phase, hashes, state size, best/eval metadata, committed history spans/frontier | Run store |
| `SHA256SUMS` | Checksums của các file checkpoint payload, không tự tham chiếu nó | Run store |
| `latest.json` | Con trỏ checkpoint mới nhất được publish để resume | Run store |
| `best_gopro.json` | Con trỏ checkpoint thắng chọn PSNR và eval chứng minh | Evaluator/run store |
| `evaluation.json` | Checkpoint hash, dataset hash, protocol, môi trường, purpose, status và cờ validity theo §12.3 | Evaluator |
| `per_image.csv` | sample_id và năm metric không làm tròn sớm; subset nếu có | Evaluator |
| `summary.json` | Số ảnh, mean metrics, subset summaries, completeness, metadata | Evaluator |
| `roi_manifest.json` | sample IDs, tọa độ crop và quy tắc chọn cố định cho figures | Reporting |
| `panels/` và `restored_preview/` | Ảnh minh họa; preview quantization được ghi rõ | Reporting |
| `reports/curves/history_manifest.json` | History source checkpoint, committed attempt spans/hashes, evaluation IDs, missing/partial flags, schema và generation timestamp | Reporting |
| `reports/curves/epoch_history.csv` | Một dòng/epoch hoàn chỉnh theo lịch sử checkpoint; sample-weighted pixel/FFT/total, LR, update/sample counts, times và memory peaks | Reporting |
| `reports/curves/evaluation_history.csv` | Một dòng/mốc GoPro evaluation đã commit: epoch, step, checkpoint/eval IDs, 5 metrics, best-so-far, time và provenance | Reporting |
| `reports/curves/training_curve.csv`, `training_curve.png/svg` | Canonical plot data và overview loss/PSNR, trục epoch và gaps rõ ràng | Reporting |
| `reports/curves/*.png`, `*.svg` | Một cặp file mỗi metric/loss/LR/speed/VRAM/time; xuất headless, units và source labels | Reporting |
| `final_metrics.csv` | Kết quả cuối GoPro/HIDE gắn checkpoint đã chọn | Reporting |
| `reproduction_report.md` | Protocol, số tự đo, delta với paper, assumptions và hạn chế | Reporting + người nghiên cứu |
| `STOP_REQUEST.json` | Request ID, reason, time, target run/attempt, deadline nếu có | CLI control |
| `writer.lock`, `owner.json` | Lock hệ điều hành đang giữ và metadata chẩn đoán | Run store |

Log là lịch sử quan sát, không phải nguồn restore model/optimizer. Sau hard crash, log có thể chứa steps đã chạy nhưng chưa nằm trong checkpoint. Checkpoint giữ history frontier và partial accumulator để chọn đúng prefix đã commit; bản tổng hợp phải nhận biết attempt/rollback, không tính steps bị replay thành số updates hợp lệ tăng thêm. Không chỉ sort theo timestamp rồi lấy record cuối cùng; quy tắc chính xác xem §12.6–12.9.

### 9.4. Kết quả so sánh và export

~~~text
comparisons/
  COMPARISON_ID/
    selection.json
    main_results.csv
    ablation_results.csv
    delta_vs_paper.csv
    convergence_epoch.csv
    convergence_evaluation.csv
    convergence_manifest.json
    figures/
      convergence_psnr.png / .svg
      convergence_ssim.png / .svg
      convergence_ms_ssim.png / .svg
      convergence_vif.png / .svg
      convergence_mse.png / .svg
      convergence_pixel_loss.png / .svg
      convergence_best_psnr.png / .svg
      psnr_vs_updates.png / .svg
      psnr_vs_gpu_time.png / .svg
      ablation_comparison.png / .svg
    report.md
exports/
  EXPORT_ID/
    model_weights.pt
    model_config.yaml
    assumptions.json
    metrics.json
    manifest.json
    SHA256SUMS
transfers/
  outgoing/
    TRANSFER_ID/
      transfer_manifest.json
      run_bundle.tar
      SHA256SUMS
~~~

`selection.json` liệt kê chính xác sáu run/checkpoint/evaluation IDs. `convergence_epoch.csv` và `convergence_evaluation.csv` là dữ liệu long-form theo experiment/run_id để vẽ so sánh, `convergence_manifest.json` ghi source history IDs, mức hoàn tất và protocol compatibility. Không suy ra đường cong từ một giá trị PSNR cuối trong paper. `model_weights.pt` chỉ để inference; không được dùng thay `state.pt` khi cần resume. Export không tự công khai dữ liệu hoặc upload ra bên ngoài.

### 9.5. Chính sách giữ và dọn

- Luôn giữ checkpoint latest và best, các checkpoint đang chờ evaluation và checkpoint nằm trong transfer chưa hoàn tất.
- Có thể giữ thêm 3 checkpoint gần nhất và các mốc định kỳ; con số retention là lựa chọn vận hành.
- Mỗi checkpoint là bất biến. Không ghi đè state.pt đã được manifest/evaluation tham chiếu.
- Không lưu output float của toàn bộ 1111 ảnh ở mọi lần đánh giá trừ khi thực sự cần; lưu per-image metrics và một bộ qualitative cố định là mặc định hợp lý.
- Nếu xuất ảnh full để tính lại metric sau này, giữ float/lossless representation theo protocol; PNG preview 8-bit không thay thế output float khi đánh giá PSNR/SSIM.
- Formal reports phải gắn với artifacts còn truy xuất được; không xóa checkpoint tốt nhất sau khi xuất bảng.

<a id="s10"></a>

## 10. Hợp đồng cấu hình và chuyển máy

### 10.1. Resolve cấu hình

Thứ tự resolve: base → model/data/training/evaluation → experiment override → mode policy → machine/runtime. Parser phải kiểm tra namespace: machine không được ghi đè learning rate, crop, loss hoặc số stages.

Danh tính khoa học gồm `protocol_id=diconat_ref_v3_1`, architecture, initialization policy, data manifest và blur variant, transforms, batch semantics, optimizer/scheduler, precision, seed, evaluation protocol và assumptions. Absolute roots, số phiên, log interval và tên host không thuộc danh tính khoa học.

Execution identity gồm uv/Python build, lock/pyproject hashes, backend implementation/build, framework, CUDA/cuDNN, GPU/driver và các numerical flags. Đổi execution identity có thể chuyển một resume thành `migrated` dù recipe khoa học không đổi.

### 10.2. Mẫu machine config

Đây là ví dụ cấu hình, không phải code model:

~~~yaml
machine_id: ubuntu_server
paths:
  gopro_root: /data/GOPRO_Large
  hide_root: /data/HIDE
  output_root: /persistent/experiments/diconat
  cache_root: /persistent/cache/diconat
device:
  cuda_index: 0
loader:
  num_workers: 4
  pin_memory: true
  persistent_workers: true
  prefetch_factor: 2
session:
  max_seconds: null
  stop_grace_seconds: 120
checkpoint:
  every_n_updates: 100
  every_n_seconds: 300
  keep_recent: 3
monitoring:
  tensorboard_enabled: true
  tensorboard_step_interval: 20
  curve_refresh_every_epochs: 10
  export_png: true
  export_svg: true
~~~

Các giá trị workers/cadence/grace/monitoring trên là đề xuất vận hành, không phải thông số tác giả. Formal luôn ghi step record, epoch aggregates và mỗi lần evaluation đầy đủ; tensorboard_step_interval chỉ điều khiển live display, curve_refresh_every_epochs chỉ điều khiển render, không ảnh hưởng updates hoặc eval cadence. Grace 120 giây phải được điều chỉnh từ thời gian checkpoint thực tế và giới hạn server; không phải bảo đảm process luôn thoát trong 120 giây.

Mẫu WSL cùng schema, chỉ thay machine_id và roots thành đường dẫn /home/... phù hợp. `cuda_index` là ordinal trong GPU được process nhìn thấy; nếu server đã đặt CUDA_VISIBLE_DEVICES, cuda:0 có thể không trùng số vật lý trong nvidia-smi.

Nếu num_workers=0, resolver đặt persistent_workers=false và không truyền prefetch_factor vào DataLoader. Đây là kiểm tra cấu hình cần có để profile debug một process cũng chạy được.

### 10.3. Trường được phép đổi khi resume

| Thay đổi | Hành vi |
|---|---|
| Absolute data roots/output root | Cho phép khi manifest và checkpoint hashes khớp |
| Live TensorBoard/plot refresh interval, checkpoint cadence, session length | Cho phép; ghi sự kiện; không tắt canonical step/epoch/eval history của formal |
| Workers/prefetch | Chỉ cho phép sau khi stateless transforms và ordered loading đã được nghiệm thu |
| GPU/driver/OS/Python build/uv.lock/backend version | Ghi execution diff; strict có thể từ chối, migrated cần compatibility checks; đổi math/metric semantics không được resume cùng recipe |
| Batch size, accumulation semantics, patch size, loss, seed, dataset nội dung | Từ chối như resume cùng recipe; tạo run mới nếu muốn thí nghiệm khác |
| Model topology hoặc block order | Không load strict cùng run; yêu cầu run/model identity mới |
| Reset optimizer hoặc scheduler | Không được gọi là resume tương đương |

`migrated` không phải nút bỏ qua mọi mismatch. Thay attention backend chỉ được xem là execution change khi chứng minh cùng operator semantics; nếu thay RPB/boundary/scale thì đó là thay model.

### 10.4. Kiểm tra cấu hình đã khóa

Không tạo formal run với các giá trị `auto` hoặc `null` cho encoder depth, block order, attention semantics hoặc augmentation policy. Mỗi mục phải có giá trị cụ thể và source decision. Một giả định được ghi nhận có thể được chấp nhận cho bản tái triển khai độc lập; kết quả sau đó phải nói rõ mức độ tương ứng với paper.

### 10.5. Fingerprint và phê duyệt thực thi

`HOST_ID` lấy từ `machine_id` do người vận hành đặt duy nhất cho từng môi trường chạy; regex `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`. Approval canonical ở repository root tại `environment/approvals/HOST_ID/EXECUTION_FINGERPRINT/environment_approval.json`. `EXECUTION_FINGERPRINT` là SHA-256 hex lowercase trên metadata chuẩn hóa dưới schema `execution_fingerprint_v1`:

| Field | Nội dung bắt buộc |
|---|---|
| `schema` | Literal `execution_fingerprint_v1` |
| `os` | OS ID/version từ `/etc/os-release`, kernel release, arch, Linux native hoặc WSL2 |
| `gpu` | NVIDIA device UUID, tên, compute capability, tổng bộ nhớ byte, driver version; dùng GPU mà process được cấp |
| `python` | Implementation, version, build/distribution ID, uv version, hash `.python-version` |
| `dependencies` | SHA-256 raw bytes của `uv.lock` và `pyproject.toml`; map `distribution_name` → exact installed version cho environment, chuẩn hóa tên theo PEP 503; Torch CUDA build, cuDNN version |
| `source` | Git commit và tree hash; formal yêu cầu clean tracked source và dependency/config đã commit. Formal từ chối executable source/config untracked. Local machine profile và generated artifacts bị ignore đúng quy ước repo. |
| `attention` | Backend ID, implementation version (`torch_native_unfused_rpb@1`), SHA-256 nội dung source attention; nếu phê duyệt backend khác, ghi thêm artifact/build hash |
| `numerics` | Tất cả flags và biến môi trường bắt buộc tại §5.8, giá trị đọc trong process đã cấu hình; mode train/eval ghi theo recipe thay vì trạng thái tại thời điểm collect |

Chuẩn hóa strings NFC, versions dưới dạng string và các integer/bool dưới dạng JSON tương ứng; không đưa absolute roots, thời điểm, hostname, `HOST_ID`, GPU ordinal logic hay giá trị elapsed vào fingerprint. Serialization là UTF-8 không BOM, sort keys đệ quy, separators `(',', ':')`, `ensure_ascii=False`, `allow_nan=False`, không newline. Hash lowercase hex trên byte đã serialize. Trường bắt buộc thiếu làm preflight fail. `HOST_ID` nằm ở đường dẫn tra cứu và approval metadata, tách khỏi fingerprint.

G8 đọc kết quả G0–G7, metric tests và bằng chứng kiểm thử §14.1–14.3. Dùng fixtures để kiểm tra quy tắc hoàn thành §14.4 trước formal; chưa cần kết quả train 3.000 epochs để cấp approval. Nếu đạt, G8 ghi report tổng hợp rồi sinh approval atomically với schema `environment_approval_v1`, `host_id`, `execution_fingerprint`, `execution_metadata`, `status="PASS"`, `gates` chứa entries G0–G8, `coverage` liệt kê sáu scientific config hashes, manifest hashes, backend ID và storage đã kiểm, cùng `created_at_utc`. Mỗi gate entry gồm `status`, `report_path` tương đối từ `RUNS_ROOT`, `report_sha256`. G8 đọc reports đầu vào và tự tạo report tổng hợp, không dùng approval của chính nó. Nghiệm thu dùng smoke/pilot và fixtures, kể cả bài thử transfer.

Formal CLI tự thu thập metadata, đọc approval canonical, xác minh schema, host, fingerprint, trạng thái và coverage G0–G8, kiểm SHA-256 của reports và identities. Approval thiếu, fail, hết hiệu lực do input nghiệm thu thay đổi, hash sai hoặc fingerprint lệch dẫn đến từ chối kèm lý do trước khi tạo run/attempt. `doctor`, benchmark, tests và nghiệm thu chạy được trước khi có approval. Nếu đổi `RUNS_ROOT`, phải giữ nguyên report paths tương đối và hash khi chuyển evidence hoặc tạo evidence mới; điều kiện storage vẫn áp dụng theo §14.5.

Lúc tạo formal run, sao nguyên bytes approval vào `RUN_DIR/provenance/environment_approval.json` và attempt đầu tiên. Mọi formal resume/import để chạy tiếp xác minh lại approval ở đích, lưu `attempts/ATTEMPT_ID/environment_approval.json` và hash vào `environment.json`; snapshot lúc tạo run giữ nguyên. Destination import chỉ để lưu trữ/plot có thể thực hiện kiểm toàn vẹn bundle mà chưa chạy training. `strict` yêu cầu cùng fingerprint với checkpoint đã chứng minh parity; fingerprint khác chỉ xét `migrated` theo §11.9 và phải có approval hợp lệ ở đích.

<a id="s11"></a>

## 11. Training, ngắt, checkpoint và resume

### 11.1. Counters và phase

| Trường | Ý nghĩa |
|---|---|
| `epoch_index` | Epoch đang xử lý, bắt đầu từ 0 |
| `completed_epochs` | Số epoch đã hoàn tất việc kết thúc epoch, gồm scheduler |
| `global_step` | Số optimizer updates đã hoàn tất trong lịch sử checkpoint hiện tại |
| `next_sample_position` | Vị trí trainer đã commit trong hoán vị của epoch, không tính prefetch |
| `checkpoint_sequence` | Số thứ tự snapshot; phân biệt nhiều checkpoint cùng global_step |
| `phase` | Công việc logic tiếp theo khi resume |

| Phase | Ý nghĩa | Hành vi resume |
|---|---|---|
| `TRAIN` | Còn batch của epoch hiện tại | Tiếp tục đúng vị trí đã commit |
| `EPOCH_FINALIZE_PENDING` | Batch cuối đã update, scheduler/counters cuối epoch chưa hoàn tất | Xử lý đúng một lần rồi chuyển phase |
| `EVAL_PENDING` | Đã đến mốc GoPro evaluation | Đánh giá checkpoint được chỉ định, rồi xét còn epoch hay đã hoàn tất training |
| `TRAINING_COMPLETE` | Đã đủ updates/epochs; còn final evaluation/report nếu cần | Không chạy optimizer thêm |
| `FINISHED` | Training và các công việc cuối đã kết thúc, đạt hoặc chưa đạt protocol | Không chạy optimizer hoặc scheduled eval thêm; đọc/export hoặc đánh giá ngoài lịch |

`run.json.status` dùng `RUNNING`, `STOPPED`, `FAILED`, `FINISHED`. `training_complete=true` khi epoch cuối đã finalize và commit, kể cả khi phase còn `EVAL_PENDING`. `protocol_complete=false` cho đến khi phase=`FINISHED` và kiểm tra §14.4 đạt. Khi `FINISHED` nhưng chưa đạt, lưu `protocol_failure_reasons`. Phase `TRAINING_COMPLETE` điều phối HIDE và báo cáo cuối sau scheduled GoPro eval cuối. Không dùng status thay cho `phase`: run STOPPED vẫn có thể phải tiếp tục ở EVAL_PENDING.

### 11.2. Recipe số học và thứ tự một optimizer update

Dùng `torch.optim.Adam` với `lr=1e-4`, `betas=(0.9,0.999)`, `eps=1e-8`, `weight_decay=0`, `amsgrad=False`, `maximize=False`, `capturable=False`, `differentiable=False`, `foreach=False`, `fused=False`, `decoupled_weight_decay=False`. Khởi tạo `StepLR(step_size=500,gamma=0.5)`, gọi `scheduler.step()` đúng một lần khi finalize epoch sau optimizer updates. `zero_grad(set_to_none=True)`; accumulation=1; không gradient clipping. Chỉ đăng ký mỗi parameter dùng chung một lần. Loss final-stage là `mean(abs(pred-target)) + lambda_fft*mean(abs(fft2(pred)-fft2(target)))`, FFT axes `(-2,-1)`, `norm="backward"` và complex64 từ FP32. `lambda_fft=0.1`, riêng `no_fft` đặt 0 và bỏ tính FFT; raw FFT loss là null, weighted FFT loss là 0. Numerical flags theo §5.8.

Lấy đúng batch → zero gradients → forward → loss trên output cuối → backward → optimizer update → đồng bộ trạng thái cần thiết → tăng global_step và commit data cursor.

Ghi step event với batch size thực và global_step sau update; cập nhật loss sums/resource counters. Chỉ tại mốc nhất quán này mới publish checkpoint chuẩn. Với cấu hình đủ VRAM, dùng batch4 thật, không cần gradient accumulation. Hỗ trợ accumulation không nằm trong yêu cầu bắt buộc phiên bản đầu; nếu bổ sung phải đặc tả riêng last partial group và checkpoint gradients.

Signal handler chỉ đặt cờ. Không gọi torch.save giữa một Adam update chưa xong, không lưu checkpoint hỏng sau lỗi CUDA rồi đánh dấu thành công.

### 11.3. Trạng thái checkpoint

`state.pt` phải chứa:

- Model parameters và buffers.
- Adam state, parameter groups và step counters.
- Scheduler state và learning rate hiện tại.
- Counters/phase, epoch permutation int64 và next_sample_position, manifest hash, hai domain RNG IDs, NumPy version, base seed và epoch_id theo §6.5.
- Partial epoch accumulator (sample count, sums pixel/FFT/total, LR, durations, memory maxima), committed history frontier gồm attempt/span byte offset/hash hoặc sequence IDs, parent checkpoint ID và evaluation history references. Không reset accumulator khi resume giữa epoch.
- Python/NumPy/PyTorch CPU/CUDA RNG và các generator riêng.
- Config/manifest identities, transform version và precision flags.
- Best checkpoint/score metadata và evaluation đang chờ.
- Scaler state nếu sau này có chế độ AMP; baseline không cần.

Checkpoint nên dùng tensors và primitive containers để không phụ thuộc pickle của class riêng thay đổi theo code. Khôi phục RNG sau khi dựng các objects tiêu thụ randomness và trước khi tiếp tục chuỗi lấy mẫu/forward. Chỉ gọi seed=100 lần nữa không thay thế việc restore RNG. PyTorch khuyến nghị lưu optimizer cùng model cho resume. [T3]

### 11.4. Data stream phải tiếp tục đúng

Checkpoint lưu hoán vị 2103 mẫu của epoch hiện tại và vị trí đã được trainer sử dụng. Sau resume, bỏ queue prefetch cũ, dựng lại phần chưa dùng từ permutation/cursor và sample transform keys.

Không skip batch bằng cách âm thầm chạy qua DataLoader từ đầu mà tiêu thụ thêm global RNG. Không tính sample đã được worker đọc nhưng chưa backward là đã train. Với ordered output và transforms theo sample key, có thể thay worker count sau kiểm thử mà vẫn giữ đúng tensors được đưa vào model.

DataLoader/worker seeding dùng generator riêng, tách khỏi RNG của model và sampler. Việc tạo lại iterator khi resume không được tiêu thụ thêm RNG đang điều khiển training. Worker initialization chỉ phục vụ vận hành; nội dung crop không phụ thuộc số worker hoặc thời điểm prefetch.

### 11.5. Epoch cuối, LR và evaluation

Kết thúc epoch: hoàn tất update cuối → đánh dấu finalize pending nếu cần dừng → scheduler step một lần → cập nhật completed_epochs → nếu đến mốc đánh giá theo mode thì đặt EVAL_PENDING. Formal đánh giá mỗi 200 epoch.

Epoch 1–500 dùng `1e-4`, 501–1000 dùng `5e-5`, 1001–1500 dùng `2.5e-5`, 1501–2000 dùng `1.25e-5`, 2001–2500 dùng `6.25e-6`, 2501–3000 dùng `3.125e-6`. Scheduler chỉ step tại finalize epoch.

Khi dừng trong scheduled evaluation, giữ bản ghi `partial`, checkpoint phase `EVAL_PENDING` và đánh giá lại từ đầu từ checkpoint cố định khi resume. Chỉ `completed_valid` được cập nhật best. `completed_valid` và `completed_invalid` đều commit bookkeeping và chuyển phase. Một lỗi dữ liệu/vận hành làm lệnh thoát lỗi với phase thích hợp để phục hồi sau khi xử lý nguyên nhân.

Sau evaluation hoàn tất, nếu completed_epochs < total_epochs, đặt epoch_index=completed_epochs, chuẩn bị permutation của epoch tiếp theo đúng một lần, đặt cursor về 0 và chuyển TRAIN. Nếu completed_epochs == total_epochs, chuyển TRAINING_COMPLETE; không bắt đầu epoch 3001 hoặc tạo optimizer update mới. Ở epoch không đến lịch evaluation, áp dụng cùng quy tắc chuyển epoch ngay sau finalize. Chuyển `FINISHED` sau khi ghi trạng thái terminal cho các evaluation áp dụng và xuất báo cáo. HIDE không thể chạy vì thiếu best được ghi trạng thái theo §12.4. Run terminal thiếu mốc hợp lệ giữ `protocol_complete=false`. Lỗi I/O có thể retry ở phase thích hợp; không reset epoch hoặc lặp evaluation đã commit.

### 11.6. Commit checkpoint an toàn

1. Dừng thay đổi state và tạo snapshot CPU nhất quán; flush/fsync prefix history tham chiếu, lưu committed frontier/parent và partial epoch accumulator cùng snapshot. Không publish checkpoint có frontier vượt quá durable logs.
2. Ghi vào `checkpoints/.staging/UNIQUE_ID/` trên cùng filesystem.
3. Flush/fsync phù hợp, tính hash và ghi manifest.
4. Hoàn tất thư mục checkpoint bất biến; ghi và flush/fsync lineage ledger trước khi publish latest. Chỉ lineage được pointer đã commit tham chiếu mới hợp lệ.
5. Ghi con trỏ latest tạm rồi atomic replace `pointers/latest.json`.
6. Ghi sự kiện CHECKPOINT_COMMITTED; sau đó mới thực hiện retention hoặc thoát.

Không chọn checkpoint bằng “filename có step lớn nhất”. Auto-resume chỉ tin con trỏ đã commit và manifest hợp lệ. Atomic rename tránh file nửa chừng bị nhìn thấy; độ bền sau mất điện vẫn phụ thuộc flush/filesystem/storage. Nếu save bất đồng bộ, writer phải nhận snapshot độc lập, không giữ reference đến state_dict đang bị training thay đổi.

### 11.7. Latest và best

- `latest.json` phục vụ resume.
- `best_gopro.json` phục vụ lựa chọn model theo paper.
- Khi mean PSNR **chưa làm tròn** bằng nhau, chọn checkpoint của **epoch sau**.
- Không dùng epoch cũ chỉ vì đó là best để nối training đang ở epoch mới.
- Checkpoint được best/eval/bundle tham chiếu được bảo vệ khỏi retention.

State trong checkpoint được latest.json trỏ tới là nguồn chuẩn cho tiến độ và evaluation bookkeeping. Sau evaluation terminal, cập nhật bookkeeping, commit một checkpoint mới ở cùng global_step nhưng checkpoint_sequence mới với phase tiếp theo, rồi cập nhật best_gopro.json từ state đã commit. Best có thể trỏ tới checkpoint đã được dùng làm đầu vào evaluation, không bắt buộc là checkpoint bookkeeping mới.

Khi resume, đối chiếu và tái tạo best_gopro.json nếu pointer chưa khớp state đã commit. Nếu crash trước khi commit state sau evaluation, giữ EVAL_PENDING và chạy lại evaluation cố định; một summary mồ côi chưa được commit không tự thay best. Nếu crash sau publish latest nhưng trước cập nhật best pointer, chỉ cần dựng lại pointer từ state. Kiểm thử phải bao gồm cả hai ranh giới này.

### 11.8. Yêu cầu dừng và giới hạn phiên

Hỗ trợ Ctrl+C, SIGTERM khi hệ thống có thời gian grace, hoặc CLI stop ghi STOP_REQUEST.json. Mọi đường vào hội tụ về một cơ chế stop flag và save ở safe point.

`session.max_seconds` chỉ là giới hạn sử dụng GPU của attempt. Không tính lại total_epochs hoặc LR theo số giờ phiên. Trainer tự yêu cầu dừng sớm theo deadline trừ grace đã benchmark. Nếu kernel/ổ đĩa treo hoặc máy bị cắt không báo trước, không có bảo đảm lưu được update hiện tại.

### 11.9. Hai mức resume

| Mức | Mục tiêu | Điều kiện |
|---|---|---|
| `strict` | Khớp với training liên tục trong môi trường đã chứng minh parity | Cùng scientific identity, execution recipe phù hợp, deterministic operators, đầy đủ state |
| `migrated` | Tiếp tục đúng trạng thái khi chuyển môi trường | Scientific identity không đổi; execution diff được kiểm tra/ghi nhận; không cam kết bitwise |

PyTorch không bảo đảm tái lập tuyệt đối giữa mọi release/platform/GPU. NATTEN cũng có backend với backward không deterministic hoặc có hạn chế khi bật deterministic mode. Mức strict chỉ được gắn sau kiểm thử trên cùng execution fingerprint; không gắn nhãn chỉ vì đã đặt một cờ. [T2], [N2]

### 11.10. Chuyển giữa server và WSL

1. Stop source, xác nhận checkpoint commit và process đã trả GPU.
2. Export run bundle bắt buộc gồm latest, best nếu đã có và khác latest, cùng mọi checkpoint đang được pending evaluation tham chiếu; kèm evaluation records chứng minh lựa chọn.
3. Bundle giữ state/manifest/pointers/config/assumptions/data manifests/provenance, canonical history frontier/ancestry ledger, toàn bộ committed step/epoch records, mọi GoPro evaluation summaries/metadata và chẩn đoán invalid đã commit, evidence best và timings cần cho đường cong. Giữ approval snapshots theo attempt và mọi kết quả HIDE terminal đã commit. Có thể bỏ event TensorBoard/preview có thể tái tạo. Dataset ở đích phải khớp manifest. Kiểm tra toàn bộ hash/prefix của phần committed.
4. Copy bundle hoàn chỉnh; kiểm tra SHA-256 ở đích.
5. Import vào output root mới; không copy writer lock sống; từ chối bundle có con trỏ bắt buộc trỏ tới checkpoint bị thiếu hoặc thiếu committed history/evaluation records. Regenerate canonical CSV/figures trên đích, tiếp tục attempt mới, không overwrite history cũ.
6. Kiểm tra manifest/dữ liệu và approval tại máy đích, snapshot approval theo attempt mới và ghi migration source→destination.
7. Resume với classification strict/migrated phù hợp.

Lock local chỉ bảo vệ một run directory trên cùng hệ thống tệp. Nó không ngăn hai máy cùng train hai bản copy độc lập. Quy trình chuyển giao phải dừng source trước; không giả vờ một file lock là distributed locking.

<a id="s12"></a>

## 12. Evaluation và báo cáo khoa học

### 12.1. Inference chính thức

- Dùng checkpoint cố định, model.eval và không xây graph backward.
- Native resolution, batch size 1.
- Reflection padding bottom/right để H,W chia hết 4 khi cần; crop output về kích thước gốc.
- Clip restored/reference theo protocol [0,1].
- Formal chạy toàn ảnh với padding/crop §6.6; không dùng TTA, resize hoặc tile.
- Evaluation không tiêu thụ hoặc làm đổi RNG dành cho training; sau eval phục hồi trạng thái train phù hợp.

Nguồn: [P1] (Sections 3.6.2–3.6.3).

### 12.2. Cài đặt chính xác năm metric

#### 12.2.1. Tiền xử lý và reduction chung

- Chạy model native image sau padding §6.6, crop về native size, rồi clip restored/reference RGB vào[0,1]. Không lưu PNG rồi đọc lại để tính bốn metric RGB floating.
- PSNR/MSE/SSIM3D/VIF: cast CPU FP64 ở bước metric; MS-SSIM: CPU FP32 với PIQ0.8.0. **Dtype/device là A**, paper không công bố đầy đủ.
- Evaluation batch1. Tính từng metric cho từng ảnh, rồi **arithmetic mean của per-image scores**. Không pooling MSE của cả dataset rồi lấy log, không weight ảnh theo pixel count.
- Không round per-image scores trước khi aggregate. Chỉ format bảng hiển thị cuối.
- NaN/Inf ở model output trước metric là lỗi run; không sửa bằng `nan_to_num`.
- Bộ năm metric yêu cầu mỗi chiều ảnh tối thiểu161 vì MS-SSIM. Nếu ảnh không đáp ứng, ghi invalid với sample ID; không resize hoặc đổi số scales. VIF riêng cũng phải kiểm tra đủ kích thước cho mọi valid-filter window, không tính mean của array rỗng.

#### 12.2.2. PSNR và MSE

\[
m=\operatorname{mean}_{HWC}\left[(\hat X-Y)^2\right],\qquad
\mathrm{PSNR}=10\log_{10}(1/m),\qquad
\mathrm{MSE}_{255}=255^2m.
\]

Không quantize trước MSE; không chuyển Y channel cho PSNR. Nếu m=0: PSNR=+∞, không epsilon/cap. JSON strict ghi `value:null,status:"positive_infinity"`; CSV có thể ghi`inf`. Dataset mean có +∞ thì +∞ theo arithmetic mean; không bỏ ảnh identity.

#### 12.2.3. SSIM3D

P:DC §3.6.2 — **H×W×3 là một volume ba chiều**, Gaussian window11×11×11, sigma1.5, replicate extension, population covariance; mean map trên H,W,C.

Chốt constants theo SSIM reference: `K1=0.01,K2=0.03,L=1`, do đó `C1=1e-4,C2=9e-4` (R:SSIM reference; DC chưa công bố riêng các constants). Gaussian là tích ba vector chuẩn hóa có tọa độ−5…5. Dùng full map với padding replicate5 trên **cả ba trục**, kể cả trục channels dài3.

\[
\mu_x=G*x,\quad\sigma_x^2=G*(x^2)-\mu_x^2,\quad
\sigma_{xy}=G*(xy)-\mu_x\mu_y,
\]

\[
S=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}.
\]

Giữ population moments; không Bessel correction, không clamp covariance/SSIM map, không lấy SSIM2D từng kênh rồi trung bình. Các lựa chọn không bổ sung clamp là A theo công thức reference.

#### 12.2.4. MS-SSIM: PIQ0.8.0 chính xác

Khóa call contract:

```python
piq.multi_scale_ssim(
    prediction, reference,
    kernel_size=11,
    kernel_sigma=1.5,
    data_range=1.0,
    reduction="none",
    scale_weights=None,
    k1=0.01,
    k2=0.03,
)
```

Paper pin PIQ0.8.0; arguments/defaults chi tiết là R: source PIQ tại tag chính xác. Inputs là FP32 RGB NCHW contiguous; không quantize; không gọi loss class thay metric.

**Các chi tiết bắt buộc:**

1. `scale_weights=None` sử dụng trực tiếp `[0.0448,0.2856,0.3001,0.2363,0.1333]`, tổng1.0001, **không normalize**. Truyền cùng vector tường minh vào hàm lại kích hoạt normalization, làm đổi metric.
2. Gaussian 2D 11×11 valid, sigma 1.5, tính độc lập từng RGB channel. SSIM3D tại §12.2.3 có cửa sổ cả theo trục channel.
3. Năm scales. Trước avg-pool2×2 ở scale sau, `p=max(H%2,W%2)`; replicate pad `[p,0,p,0]` theo thứ tự left,right,top,bottom. Chỉ một chiều lẻ vẫn pad cả top và left.
4. Spatial mean các SSIM/CS theo từng channel; ghép CS của bốn scale đầu và SSIM scale cuối; ReLU trước exponent; product qua scales; **sau cùng** mean qua channels.
5. `reduction="none"` giữ một score/ảnh, không giữ nguyên map.
6. Minimum mỗi chiều161; input nhỏ hơn thì báo invalid, không tự giảm scales.

#### 12.2.5. VIF: quantization và algorithm

P:DC AppendixA, theo implementation pixel-domain bốn scale của tác giả VIF. Sau clip/castFP64:

\[
q_c=\lfloor255x_c+0.5\rfloor,\qquad u_c=q_c/255,
\]

\[
Y_{8}=\left\lfloor16+65.481u_R+128.553u_G+24.966u_B+0.5\right\rfloor.
\]

Đầu vào VIF là luminance8-bit16…235, đưa vào tính FP64. Không chuẩn hóa luminance về0…1 rồi giữ noise variance2. Reference đứng trước distorted image. Round-half-up là `floor(x+0.5)`, không `round` ties-to-even. CastFP64 **trước** nhân255 là lựa chọn A được khóa; xử lý giá trị FP32 thực đang biểu diễn, không sửa theo “ý định” số thập phân tại nửa mức.

| Scale | Window | Sigma | Xử lý trước moments |
|---|---:|---:|---|
| 1 | 17 | 17/5 | Không downsample |
| 2 | 9 | 9/5 | Filter ảnh hiện tại valid rồi `[::2,::2]` |
| 3 | 5 | 5/5 | Như trên |
| 4 | 3 | 3/5 | Như trên |

Ở mỗi scale: valid Gaussian filtering cho mean, second moments và cross moments; noise variance2. Chi tiết R:VIF author `vifp_mscale.m`:

- Negative variances→0.
- `g=sigma12/(sigma1_sq+1e-10)`; `sv_sq=sigma2_sq-g*sigma12`.
- Với reference variance<1e-10: g=0, sv_sq=distorted variance, reference variance=0.
- Với distorted variance<1e-10: g=0, sv_sq=0.
- Với g<0: sv_sq=distorted variance rồi g=0.
- sv_sq≤1e-10 được đưa về1e-10.
- Cộng `log10(1+g²*sigma1_sq/(sv_sq+2))` vào numerator và `log10(1+sigma1_sq/2)` vào denominator trên tất cả vị trí/scales.
- Kết quả = numerator/denominator, **không thêm epsilon ở phép chia cuối**.

Nếu reference không có thông tin và denominator=0: ghi `value:null,status:"undefined_reference_information"`, giữ sample ID, không đổi thành0/1, không `nanmean`. Dataset có undefined VIF thì `all_images_processed=true` vẫn có thể đúng, nhưng `benchmark_valid=false` và mean VIF undefined. Đây là trạng thái terminal diagnostic, không retry vô hạn khi resume.

VIF có thể>1; không clamp[0,1]. Không thay bằng `piq.vif_p`: PIQ chỉ được DC chỉ định cho MS-SSIM.

### 12.3. GoPro checkpoint selection

Ở chế độ formal, đánh giá đủ 1111 ảnh GoPro sau mỗi 200 epoch đã hoàn tất, đến hết epoch 3000. Phiên bản đầu lưu đủ năm metrics ở mỗi lần full evaluation để đối chiếu paper dễ dàng; PSNR là metric duy nhất dùng chọn best. Quyết định lưu cả năm ở mọi mốc là thiết kế dự án, có chi phí evaluation tương ứng.

Evaluator ghi độc lập `all_images_processed`, `benchmark_valid` và `status`. Mỗi record đi qua preprocessing/inference/metrics đúng một lần trong lần đánh giá đang chạy. Ba trạng thái dùng cho scheduled evaluation:

| Status | Điều kiện | Tác động |
|---|---|---|
| `partial` | Chưa xử lý hết do stop hoặc lỗi vận hành | `all_images_processed=false`, `benchmark_valid=false`; không chọn best. Resume chạy lại checkpoint cố định nếu phase còn pending. Một ảnh thiếu/hỏng là lỗi dữ liệu và phải sửa trước khi tiếp tục. |
| `completed_valid` | Đủ ảnh và cả năm metric đáp ứng hợp đồng | `all_images_processed=true`, `benchmark_valid=true`. Dùng mean PSNR chưa làm tròn để chọn best; `+∞` hợp lệ và xếp cao hơn số hữu hạn, hai giá trị bằng nhau chọn epoch muộn. |
| `completed_invalid` | Đủ ảnh đã được xử lý nhưng có metric không xác định/không hợp lệ theo §12.2 | `all_images_processed=true`, `benchmark_valid=false`. Lưu số đã đo và chẩn đoán theo sample, commit trạng thái terminal, tiếp tục training và không tự re-evaluate khi resume. Loại mốc khỏi best và khỏi số mốc hợp lệ. |

NaN/Inf ở model output là lỗi run. Các metric không xác định có ô CSV trống và JSON `null` kèm `status`/reason. `+∞` của PSNR dùng encoding tại §12.2.2; plot có thể đánh dấu trục với nhãn `+∞` riêng, không thay bằng một giá trị hữu hạn. Một scheduled evaluation commit terminal duy nhất được ghi chính thức cho mỗi mốc trên lineage hiện tại. Manual re-evaluation có ID/purpose riêng, không thay các mốc hay best đã commit. Sau đủ 3.000 epochs, run thiếu mốc hợp lệ có trạng thái training hoàn tất nhưng protocol chưa đạt (§11.1, §14.4).

Protocol này dùng GoPro test vừa chọn checkpoint vừa báo cáo. Phải nêu hạn chế đó trong báo cáo. Một protocol có validation split độc lập là thí nghiệm khác; không thay âm thầm trong nhóm formal tái lập. [P1] (Section 3.6.3; Section 5)

### 12.4. HIDE

HIDE final chỉ áp dụng cho baseline formal sau khi hoàn thành 3.000 epochs, dùng `best_gopro` hợp lệ. Nếu chưa từng có best hợp lệ, ghi `not_evaluated_no_valid_best`; HIDE và protocol baseline chưa đạt. Nếu có best nhưng thiếu mốc GoPro hợp lệ, vẫn đánh giá HIDE bằng best đó và ghi protocol chưa đạt. Lưu trạng thái HIDE terminal theo §12.3, checkpoint ID và evaluation ID trong committed state trước khi tạo báo cáo cuối. HIDE `completed_invalid` kết thúc đánh giá với protocol chưa đạt; HIDE `partial` có thể tiếp tục lại từ đầu khi resume phase `TRAINING_COMPLETE`. Không fine-tune, sweep, chọn checkpoint bằng HIDE hoặc vẽ đường cong HIDE. Manual audit trước formal dùng output kiểm tra riêng.

Aggregate toàn bộ 2025 ảnh theo từng ảnh. Nếu báo HIDE1/HIDE2, dùng mapping subset đã kiểm chứng và image counts từ manifest test. Không lấy số lượng subset của toàn dataset làm trọng số test, không lấy trung bình hai subset ngang nhau khi số ảnh khác nhau.

### 12.5. Báo cáo kết quả

`main_results.csv` và `ablation_results.csv` chứa tối thiểu: experiment, run_id, seed, completed_epochs, global_step, selected_checkpoint, selected_epoch, dataset/split, số ảnh, năm metrics, model parameters, code/config/data/backend identities, deviations, source evaluation IDs.

`delta_vs_paper.csv` chứa cột tự đo, cột tham chiếu và hiệu số có dấu. Với ablation, tính thêm chênh lệch với baseline **của chính dự án**, không chỉ trừ baseline của paper.

`report.md` giải thích: mục tiêu, assumptions, protocol thực hiện, kiểm thử resume, môi trường, kết quả, sai khác, những run chưa hoàn tất và giới hạn. Nếu chỉ có một seed, không suy ra significance từ chênh lệch nhỏ.

Các ảnh qualitative phải dùng cùng sample/ROI giữa model variants. Các curves phải ghi đơn vị rõ ràng (epoch/update/GPU allocation time), tách wall-clock time có nghỉ khỏi thời gian GPU được cấp. Quy tắc lịch sử và hình vẽ bắt buộc ở các mục dưới đây.

### 12.6. Convergence monitoring: ghi theo update, tổng hợp theo epoch

Mục tiêu là quan sát tối ưu hóa, chất lượng phục hồi và hiệu quả tính toán; không thay đổi loss/scheduler/evaluation của formal run chỉ để có nhiều điểm plot hơn.

**Mỗi update (bắt buộc trong formal)** ghi một record `train_steps.jsonl` sau optimizer update thành công:

| Trường | Nội dung |
|---|---|
| identity | schema_version, run_id, attempt_id, event_sequence, epoch_index (0-based), global_step, next_sample_position, batch_size_actual |
| loss | `pixel_loss`, `fft_loss_raw` (nullable), `fft_loss_weighted`, `total_loss` chưa làm tròn; detach scalars để ghi log, không giữ computation graph |
| learning rate | LR thực sự dùng cho update này, không phải LR sau scheduler step |
| time | wall-clock UTC để audit, monotonic elapsed train step/attempt; không trừ UTC giữa hai máy để tính thời gian train |
| resources | throughput/timing samples, CUDA memory allocated/reserved peaks theo cửa sổ đo; đơn vị bytes và seconds rõ ràng |

Loss paper = mean L1 + lambda × mean modulus complex FFT difference. Với `no_fft` (lambda=0), không bắt buộc tính FFT để tối ưu; ghi raw FFT `null` nếu không đo, weighted FFT=0, total=pixel. Nếu tính diagnostic FFT detached thì ghi tên/provenance riêng, không cộng vào objective và không thay đổi trajectory. Không biểu diễn `null` thành zero raw FFT. Giữ đủ precision khi ghi (không format 3–4 chữ số thập phân rồi làm mất thông tin).

**Mỗi epoch hoàn chỉnh**: formal có 526 updates, 2103 samples, batch cuối 3 mẫu. Tính mean theo số mẫu thực, vì mỗi crop cùng kích thước:

`epoch_mean_loss = sum(batch_mean_loss * batch_size_actual) / sum(batch_size_actual)`.

Áp dụng độc lập cho pixel, raw FFT nếu có, weighted FFT và total. Không dùng trung bình đơn giản của 526 batch means. Tích lũy sums/counts ở state trong suốt epoch; save cả accumulator ở checkpoint giữa epoch. Epoch finalize chỉ xuất một epoch aggregate khi tất cả updates và bookkeeping đã hoàn tất. Nếu epoch dở, thể hiện số steps riêng ở status/TensorBoard; không giả thành completed epoch. `epoch_history.csv` có các cột: run_id, experiment, seed, epoch (1-based), global_step_end, updates, samples, pixel_loss_mean, fft_loss_raw_mean (nullable), fft_loss_weighted_mean, total_loss_mean, lr_used, lr_next, train_seconds, eval_seconds (nullable cho epoch không eval), checkpoint_seconds, cumulative_train_seconds, cumulative_gpu_allocated_seconds_at_epoch, images_per_second, steps_per_second, peak_allocated_bytes, peak_reserved_bytes, attempt_count, history_source_checkpoint_id. Nếu thiếu resource measurements, ghi null + reason, không điền 0. Không làm giả đủ 3000 rows khi run đang dở.

**LR:** log LR thực dùng (epochs 1–500: 1e-4; 501–1000: 5e-5; 1001–1500: 2.5e-5; 1501–2000: 1.25e-5; 2001–2500: 6.25e-6; 2501–3000: 3.125e-6) và `lr_next` sau finalize. Plot staircase theo epoch, log-scale khi phù hợp. Nếu implementation có khác biệt lịch ở ranh giới epoch, test phải phát hiện.

**Thời gian/VRAM:** phân biệt train-step elapsed (end-to-end, gồm data wait nếu định nghĩa vậy), evaluation, checkpoint I/O, startup/transfer và thời gian GPU được cấp. Đo bằng monotonic clock; nếu dùng CUDA events thì ghi riêng compute-only time, không cộng như wall time. Ghi `cumulative_gpu_allocated_seconds` qua mọi attempt có GPU được cấp, loại thời gian nghỉ giữa sessions; gồm overhead và compute đã replay/lost nếu đo được, không gọi nó là kernel utilization. Hard crash có thể khiến một phần allocation time không đo được; ghi lower bound/unknown, không tự suy ra. `cumulative_train_seconds` của canonical trajectory chỉ cộng steps hợp lệ. Peak memory dùng `torch.cuda.max_memory_allocated/reserved`, ghi rõ đây là PyTorch allocator, không phải total device utilization; reset/đo theo cửa sổ, gộp max qua các đoạn của cùng epoch. Nếu chưa đo được chính xác, ghi thiếu. Không synchronize thêm GPU tại mọi step chỉ để plot nếu điều đó làm méo benchmark; định nghĩa cửa sổ timing thống nhất.

### 12.7. Evaluation history và model selection

Formal đánh giá đủ 1111 ảnh GoPro ở các epoch 200, 400, …, 3000, tổng cộng 15 mốc. `evaluation_history.csv`: experiment/run_id, epoch, global_step, checkpoint_id, evaluation_id, dataset_hash, protocol_hash, num_images, psnr, ssim, ms_ssim, vif, mse, best_psnr_so_far, best_checkpoint_id, best_epoch, cumulative_train_seconds, cumulative_gpu_allocated_seconds_at_eval, evaluation_seconds, status. Canonical evaluation history gồm các mốc `completed_valid` và `completed_invalid` đã commit; có cột `all_images_processed`, `benchmark_valid` và `diagnostic_reason`. Chỉ `completed_valid` tham gia chọn best hoặc đếm 15 mốc hợp lệ. Nếu re-evaluate checkpoint ở môi trường khác hoặc đo thêm ngoài lịch, lưu evaluation riêng với purpose/reason; không tự thay lịch sử formal hay best. Giữ mọi summary theo mốc ngay cả khi model weights lịch sử được dọn theo retention đã quy định.

HIDE chỉ đánh giá cuối bằng GoPro-selected checkpoint, không có HIDE curve theo epoch trong formal protocol. Không dùng HIDE để chọn epoch. Không nội suy ra 3000 điểm PSNR/SSIM; có thể nối các điểm thật bằng đoạn thẳng như guide, dùng marker và caption `evaluation every 200 epochs`. Với scheduled `completed_invalid`, vẽ marker chẩn đoán trên trục epoch, để ô trống cho metric không xác định và ngắt đường dữ liệu chính thức tại mốc ấy. Các giá trị đo được lưu trong CSV kèm cờ invalid và không nối qua gap. Điểm evaluation epoch 0 chỉ có nếu thực sự đo và phải tách khỏi protocol. Paper công bố best PSNR, không cung cấp convergence sequence; không đặt giá trị best paper vào epoch 3000 như thể tác giả đo tại epoch đó. Nếu vẽ reference line, ghi `paper reported best` và không suy ra selected epoch.

### 12.8. Canonical history khi stop/resume, rollback và migrate

- Mỗi attempt ghi journal append-only riêng. Checkpoint giữ parent checkpoint ID, snapshot partial epoch sums/counters và committed history frontier cho các prefix/spans. Frontier phải chỉ tới records đã durable trước khi commit, kèm hash/offset hoặc event IDs đủ để tái dựng. Lưu ancestry ledger `history/lineage.jsonl` độc lập với payload weights để retention không xóa lịch sử hợp lệ.
- Sau graceful stop, resume bắt đầu từ step kế tiếp của checkpoint. Sau hard crash, records sau frontier có thể tồn tại nhưng không phải canonical; đánh dấu orphan/replayed, giữ audit log, không xóa âm thầm. Nếu rollback về checkpoint cũ, chọn lịch sử tổ tiên của checkpoint đó, không chọn record có timestamp mới hơn. Replay record thay cho record thuộc nhánh bị loại, không cộng hai lần.
- `curves.py` tái dựng canonical trajectory từ committed spans, kiểm tra uniqueness/contiguity global_step, count sample, loss aggregate và evaluation identities; chỉ gồm completed epochs và scheduled terminal evaluations đã commit. Partial diagnostics nằm ở evaluation artifacts, ngoài canonical curves. Khi active run, hiển thị live/provisional data riêng; formal report luôn ghi checkpoint frontier và trạng thái partial nếu chưa complete. Nếu logs thiếu hoặc hash lỗi, cảnh báo `history_incomplete`, không fill số liệu. Training state có thể vẫn khôi phục từ checkpoint hợp lệ; báo cáo chưa đạt nghiệm thu cho đến khi có history đủ hoặc ghi rõ mất dữ liệu.
- Transfer phải giữ các committed history spans, lineage, epoch accumulators và mọi scheduled terminal evaluation summary đã commit, kể cả invalid. Destination tiếp tục cùng run_id; attempt mới, không ghi đè attempt cũ. Export/import thử trên máy đích và chạy lại report để kiểm chứng không mất đoạn đầu. TensorBoard event files có thể giữ riêng theo attempts; canonical CSV là nguồn chính thức, không lấy raw TensorBoard event stream làm nguồn duy nhất.
- Tự regenerate báo cáo/plot từ CSV sau mỗi 10 completed epochs (mặc định vận hành), sau evaluation, stop và kết thúc run. Có thể chạy `plot` khi đang train: đọc snapshot frontier bất biến, không chặn/đổi RNG training hoặc sửa checkpoints. Ưu tiên tiến độ và checkpoint; nếu plot lỗi thì ghi lỗi reporting, không thay đổi trajectory; cuối run phải plot lại và nghiệm thu.

### 12.9. Danh mục biểu đồ và quy tắc so sánh

Mỗi run có `reports/curves/` theo §9.2. Xuất PNG (300 dpi cho báo cáo) và SVG vector, Matplotlib backend Agg, màu và legend nhất quán, axis labels/units, run_id/experiment/mode, source frontier. Đường dữ liệu thô là mặc định; nếu smoothing thì vẽ bổ sung, nêu cửa sổ và không thay CSV gốc. Không ghi hình minh họa giả vào thư mục formal. Mỗi hình phải tái tạo được từ CSV + manifest; đường cong đang chạy ghi rõ `partial`.

| Tên biểu đồ (stem) | Trục X | Trục Y / quy tắc |
|---|---|---|
| training_curve | Epoch | Overview tách panel loss và PSNR, không trộn đơn vị vào một trục |
| loss_total | Epoch | Mean total objective theo sample |
| loss_pixel | Epoch | Mean L1 pixel |
| loss_fft | Epoch | Mean raw FFT loss nếu được tính; để trống (gap) cho no_fft khi không đo |
| loss_fft_weighted | Epoch | Lambda × FFT; no_fft=0 |
| learning_rate | Epoch | LR dùng trong epoch; step plot, log-scale |
| psnr | Epoch | Mean GoPro PSNR dB, marker mỗi 200 epoch |
| ssim / ms_ssim | Epoch | Mean GoPro metric; hai hình riêng |
| vif / mse | Epoch | Mean VIF và MSE trên thang 0–255 squared; hai hình riêng |
| best_psnr | Epoch | Running best GoPro PSNR, staircase; tie chọn epoch sau |
| training_speed | Epoch | Images/s hoặc updates/s, định nghĩa elapsed window rõ |
| gpu_memory | Epoch | Peak PyTorch allocated/reserved, GiB, đo và gộp đúng |
| training_time | Epoch | Cumulative canonical train hours và allocated GPU hours nếu đủ dữ liệu |

**Comparison sáu mô hình**: selection chỉ rõ baseline + 5 ablations và các run/checkpoint/evaluation IDs đã định. `compare` sinh bảng số cuối lẫn `convergence_epoch.csv`, `convergence_evaluation.csv`, manifest và figures §9.4. Mỗi metric chung (PSNR, SSIM, MS-SSIM, VIF, MSE), pixel loss và best PSNR có một plot overlay 6 traces theo epoch; PSNR thêm theo global_step và GPU allocation hours (ghi unknown/gap khi timing thiếu). Dùng cùng dataset/protocol/seed như đã khóa; partial run có đường dừng ở mốc thực, không kéo dài. Có thể plot individual loss per run, nhưng không dùng total loss của no_fft và full model để kết luận model nào tốt hơn vì objective khác; pixel loss và common metrics là tiêu chí chung. Không tuyên bố hội tụ nhanh hơn chỉ từ chênh lệch final PSNR; đối chiếu epoch, update, GPU time và tài nguyên, không suy ra statistical significance từ một seed.

TensorBoard hiển thị scalars live theo global_step (losses/LR) và completed_epoch (epoch loss, GoPro metrics, best PSNR, timing, memory) với namespaces `train/step/*`, `train/epoch/*`, `eval/gopro/*`, `resource/*`; `SummaryWriter` trong attempt folder, flush lúc checkpoint và close lúc stop. Live events có thể chứa provisional/orphan records sau crash; label attempt riêng, không ghép mù. Canonical curves CSV/PNG/SVG mới là output chính thức.

<a id="s13"></a>

## 13. Giao diện lệnh và quy trình sử dụng

> Các lệnh `diconat` bên dưới là **hợp đồng CLI cần triển khai**, chưa phải những lệnh đang tồn tại trong một repository được giao kèm. Tên và flags phải khớp giữa README, argparse và tests khi viết code. Chạy qua `uv run --locked diconat ...` trong repo đã sync; không yêu cầu activate môi trường.

### 13.1. Danh mục subcommand

| Lệnh | Nhiệm vụ | Output chính |
|---|---|---|
| `diconat init-workspace` | Tạo folders, kiểm tra roots và machine template | Thư mục trống hợp lệ, báo cáo paths |
| `diconat doctor` | Kiểm tra môi trường và backend; chế độ `--approve` tổng hợp bằng chứng theo §10.5 | JSON report trong checks, approval khi G8 đạt |
| `diconat prepare-data` | Tạo/audit manifests | JSONL manifests/index/audit |
| `diconat inspect-model` | In layer/shape/parameter/source decisions | Model audit report |
| `diconat benchmark` | Đo compute/I/O/eval/checkpoint cost | Benchmark report riêng |
| `diconat train` | Tạo run mới từ experiment/mode | Run directory và checkpoint history |
| `diconat status` | Đọc tiến độ từ metadata/committed pointer | Status không làm thay đổi run |
| `diconat stop` | Gửi yêu cầu dừng | STOP_REQUEST; không trực tiếp kill GPU |
| `diconat resume` | Nối latest checkpoint đã commit | Attempt mới trong cùng run |
| `diconat evaluate` | Đánh giá checkpoint cố định trên dataset | Per-image CSV và summary |
| `diconat plot` | Tái dựng canonical history của một run, tạo lại loss/LR/metrics/speed/VRAM/time plots | reports/curves CSV/manifest/PNG/SVG; không chạy optimizer hoặc evaluator |
| `diconat compare` | Tạo bảng sáu experiments và overlay convergence; đọc selection có IDs cố định | Comparison directory, long-form CSV, PNG/SVG |
| `diconat export` | Xuất weights inference và provenance | Export directory |
| `diconat transfer export` | Đóng gói run đã dừng | Transfer bundle |
| `diconat transfer import` | Verify/import bundle | Run ở output root đích |

#### 13.1.1. Tham số CLI và xử lý kết quả

`--machine PATH` là bắt buộc cho `init-workspace`, `doctor`, `prepare-data`, `benchmark`, `train`, `resume`, `evaluate`, `transfer import`. Các lệnh đọc run hoặc selection lấy roots từ đường dẫn đối tượng và provenance đã lưu. Relative paths của CLI được tính từ working directory; các ví dụ chạy tại repo root. `inspect-model` yêu cầu `--experiment` và audit trên CPU/meta theo §A.5.3. `prepare-data --dataset {gopro,hide}` audit toàn bộ splits quy định cho dataset đó. `train` yêu cầu cả `--experiment` lẫn `--mode {smoke,pilot,formal}`; `benchmark` yêu cầu `--experiment`, dùng workload G4 trong run thử độc lập.

`status`, `stop`, `resume`, `evaluate`, `plot`, `export` và `transfer export` yêu cầu `--run PATH`. `resume --checkpoint latest` mặc định `latest`; chỉ chấp nhận alias này để tiếp tục run. `--compatibility {strict,migrated}` mặc định `strict`. `evaluate` yêu cầu `--checkpoint {latest,best_gopro,CHECKPOINT_ID}` và `--dataset {gopro,hide}`; chạy evaluation ngoài lịch, không đổi scheduled state/best. HIDE dùng `best_gopro` cho baseline theo §12.4; các phép thử HIDE trước đó chạy trong G3/G4. `export` nhận cùng selector checkpoint, mặc định `best_gopro`. Alias `best_gopro` chưa tồn tại dẫn đến lỗi rõ ràng, không tự chọn `latest`. `compare` yêu cầu `--selection PATH`; `transfer import` yêu cầu `--bundle PATH`.

`doctor --approve --gate-index PATH --machine PATH` là entry point của G8. Gate index là JSON map `G0`…`G7` → danh sách `{report_path, report_sha256}` tương đối từ `RUNS_ROOT`, có thêm `metric_reports` và `preflight_reports` cùng schema entry cho §14.1–14.4. G8 xác minh nội dung reports, coverage và checksums, tính fingerprint hiện tại, rồi ghi approval; người vận hành truyền index của đúng lần nghiệm thu. Doctor mặc định chỉ kiểm tra và báo trạng thái, không cấp approval. `stop --wait` hỗ trợ `--timeout SECONDS`, mặc định 120 giây, chỉ có hiệu lực khi chờ. Nếu quá hạn, giữ stop request để trainer xử lý và trả lỗi timeout.

Các lệnh trả mã `0` khi yêu cầu hoàn thành, `2` nếu đối số hoặc config sai schema và `1` nếu lỗi vận hành, timeout hoặc gate không đạt. Training kết thúc với `protocol_complete=false` trả `1` sau khi đã lưu checkpoint và chẩn đoán. Stop có chủ đích trả `0` sau khi đã commit và thoát. Lệnh tạo artifact in đường dẫn thực ở stdout và lỗi có lý do ở stderr. Lệnh `status` có thể đọc mọi trạng thái của run.

### 13.2. Khởi tạo và kiểm tra dữ liệu

~~~bash
uv run --locked diconat init-workspace --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat doctor --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat prepare-data --dataset gopro --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat prepare-data --dataset hide --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat inspect-model --experiment baseline
~~~

Doctor phải phân biệt basic CUDA PASS với attention correctness PASS và resume acceptance PASS; không in một PASS chung khi mới import thư viện.

### 13.3. Chạy smoke và pilot

~~~bash
uv run --locked diconat train --experiment baseline --mode smoke \
  --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat benchmark --experiment baseline \
  --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat train --experiment baseline --mode pilot \
  --machine configs/machines/ubuntu_server.local.yaml
~~~

Mỗi train command tạo run mới. Chạy lại cùng command không được tự nối run nào đó theo timestamp; tiếp tục một run phải dùng resume rõ ràng.

### 13.4. Chạy chính thức và dừng

~~~bash
uv run --locked diconat train --experiment baseline --mode formal \
  --machine configs/machines/ubuntu_server.local.yaml
~~~

CLI trả run directory. Trong terminal khác, dùng đúng đường dẫn đó:

~~~bash
uv run --locked diconat status --run /persistent/experiments/diconat/formal/baseline/RUN_ID
uv run --locked diconat stop --run /persistent/experiments/diconat/formal/baseline/RUN_ID
~~~

Nếu muốn chờ xác nhận đã thoát, CLI stop hỗ trợ `--wait` và timeout; nó kiểm tra checkpoint commit + process trạng thái, không chỉ kiểm tra file STOP_REQUEST đã được tạo.

### 13.5. Resume trên cùng máy

~~~bash
uv run --locked diconat resume --run /persistent/experiments/diconat/formal/baseline/RUN_ID \
  --checkpoint latest --compatibility strict \
  --machine configs/machines/ubuntu_server.local.yaml
~~~

`latest` là alias của con trỏ committed; không phải quét file số lớn nhất. Không truyền lại --experiment để vô tình đổi model khi resume; recipe đọc từ run.

### 13.6. Chuyển sang WSL

Sau khi source đã dừng:

~~~bash
uv run --locked diconat transfer export \
  --run /persistent/experiments/diconat/formal/baseline/RUN_ID
~~~

CLI trả bundle path và checksum. Chuyển bundle bằng công cụ được chọn, ví dụ scp/rsync; lệnh truyền phải dùng đường dẫn thực tế do CLI trả về. Trên WSL:

~~~bash
uv run --locked diconat transfer import --bundle /home/YOUR_USER/transfers/RUN_BUNDLE.tar \
  --machine configs/machines/wsl.local.yaml
uv run --locked diconat resume --run /home/YOUR_USER/experiments/diconat/formal/baseline/RUN_ID \
  --checkpoint latest --compatibility migrated \
  --machine configs/machines/wsl.local.yaml
~~~

Đích phải có dataset đúng manifest và code/environment tương thích. Không transfer dataset bằng cách đưa ảnh vào checkpoint.

### 13.7. Các ablation và đánh giá cuối

Dùng các experiment IDs rotation0, one_stage, no_bottleneck, attention_swap, no_fft với cùng --mode formal và machine profile. Chạy theo hàng đợi hoặc lần lượt; không tự khởi chạy đồng thời sáu process lên cùng GPU.

~~~bash
uv run --locked diconat evaluate --run /persistent/experiments/diconat/formal/baseline/RUN_ID \
  --checkpoint best_gopro --dataset gopro \
  --machine configs/machines/ubuntu_server.local.yaml
uv run --locked diconat evaluate --run /persistent/experiments/diconat/formal/baseline/RUN_ID \
  --checkpoint best_gopro --dataset hide \
  --machine configs/machines/ubuntu_server.local.yaml
~~~

Kết quả GoPro chính thức cuối lấy trực tiếp từ scheduled `completed_valid` gắn với `best_gopro`. Theo §12.4, trainer xử lý HIDE final một lần trong phase `TRAINING_COMPLETE`. Các lệnh `evaluate` trên đây chỉ đo lại checkpoint khi cần kiểm chứng; chúng lưu artifacts với purpose riêng. Lệnh compare nhận `selection.json` chọn rõ từng run; không tự chọn theo PSNR giữa nhiều lần chạy.

~~~bash
uv run --locked diconat compare --selection /persistent/experiments/diconat/comparisons/COMPARISON_ID/selection.json
uv run --locked diconat export --run /persistent/experiments/diconat/formal/baseline/RUN_ID \
  --checkpoint best_gopro
~~~

### 13.8. Theo dõi trực tiếp và xuất lại đường cong hội tụ

Từ thư mục repo trên server, sau khi `uv sync --locked`, chạy TensorBoard riêng với logdir là đúng run folder/attempts (hoặc root tương ứng nếu muốn chọn nhiều run). Ví dụ:

~~~bash
uv run --locked tensorboard \
  --logdir /persistent/experiments/diconat/formal/baseline/RUN_ID/attempts \
  --host 127.0.0.1 --port 6006
~~~

Trên máy local mở tunnel (không public port của TensorBoard):

~~~bash
ssh -N -L 6006:127.0.0.1:6006 YOUR_USER@YOUR_SERVER
~~~

Sau đó mở `http://localhost:6006`. Với WSL local, chạy cùng lệnh TensorBoard nhưng logdir là đường dẫn WSL; truy cập localhost từ trình duyệt Windows nếu networking cho phép. Nếu GPU node khác SSH login host, tunnel qua SSH jump/port theo policy cluster, không bật `--bind_all` công khai. TensorBoard chỉ đọc events; dừng TensorBoard không dừng training.

Tạo lại plots sau khi stop, giữa quá trình training (chỉ đọc committed frontier) hoặc sau transfer:

~~~bash
uv run --locked diconat plot --run /persistent/experiments/diconat/formal/baseline/RUN_ID
~~~

`plot` không gọi evaluation hoặc train; tạo tất cả CSV/PNG/SVG theo §12.6–12.9. `compare` ở §13.7 tự sinh convergence overlays cho sáu run đã chọn. Có thể chạy lại `plot`/`compare` khi cần, không cần train lại; nếu data history chưa đủ, report partial/missing, không tạo số giả. Kết quả protocol chỉ complete sau 3000 epochs, 15 mốc GoPro `completed_valid` và các yêu cầu cuối tại §14.4.

### 13.9. Kiểm thử và định dạng code

~~~bash
uv run --locked pytest -m "not gpu"
uv run --locked pytest -m gpu
uv run --locked ruff check .
uv run --locked ruff format --check .
~~~

Các test GPU chỉ chạy khi có GPU được cấp hợp lệ. Formal yêu cầu test reports thật, không coi skip vì không có GPU là PASS. Đừng chạy test/model khác trên cùng GPU đang train dài nếu chưa có tài nguyên riêng.

<a id="s14"></a>

## 14. Kiểm thử và tiêu chí nghiệm thu

### 14.1. Các kiểm thử có giá trị trực tiếp

| Nhóm | Cần xác minh | Điều kiện hoàn tất |
|---|---|---|
| Data | Đúng cặp/split/variant, manifests stable, paired crop | Counts/hashes hợp lệ; không có mẫu lỗi bị bỏ qua |
| Architecture | Sharing trong stage, độc lập giữa stages, controls đúng | Model audit + tensor trace + gradients đúng |
| Attention | Neighborhood/biên/dilation/scale/output/gradient | Khớp oracle trong dung sai khai báo; backend thực đạt |
| Loss/metrics | FFT complex, reductions, SSIM3D, VIF, per-image mean | Fixtures độc lập và reference cross-check |
| Mid-epoch resume | Cùng batches/crops/LR/optimizer/model sau restart | Kiểm thử A/B trên DiCoNAT thật |
| Epoch/LR/eval boundaries | Không step scheduler hai lần, không bỏ evaluation | Cases trước/sau batch cuối và milestone đạt |
| Checkpoint durability | Kill khi ghi, pointer cũ/mới, checksum và retention | Luôn phục hồi checkpoint committed hợp lệ |
| Migration | Source dừng, bundle đủ, strict/migrated đúng | Đúng identity/counters, compatibility report |
| Reporting | Paper vs measured, nguồn run, incomplete status; weighted epoch loss, canonical checkpoint ancestry, 15 GoPro points, PNG/SVG, comparison overlays | Không nhầm số tham chiếu hoặc partial result; crash/replay/transfer không mất hay lặp epoch/steps; test plotting headless |
| Environment | uv lock, exact pins, CPython build, wheel sources, PIQ/torchvision và Torch-native attention compatibility | Doctor+imports+forward/backward+metric fixtures; approval hash và report cho mỗi execution environment |

Không cần viết nhiều tests chỉ xác nhận function trả đúng hằng số của chính implementation. Ưu tiên những failure mode có thể làm sai kết quả sau một đợt train dài.

### 14.2. Continuous/resume acceptance

Run A và B dùng cùng initialization, data, backend và numerical flags:

1. A chạy N optimizer updates liên tục.
2. B chạy K updates, checkpoint, thoát process.
3. Khởi chạy process mới, restore B và chạy đến N.
4. So sánh sample IDs/crops, LR sequence, counters, optimizer state, weights, loss và output.

Chạy ở nhiều K: giữa epoch, batch cuối, finalize pending, eval pending và mốc LR. Test LR milestone có thể dùng fixture đặt trạng thái sát mốc để tiết kiệm tính toán, nhưng phải kiểm tra logic tương ứng của schedule thật; không cần train đủ 500 epochs chỉ để test scheduler.

Với execution mode deterministic đã được xác minh, đặt equality làm mục tiêu. Nếu có operator không deterministic, không gọi kết quả là “exact resume”; công bố sai khác và mức kiểm tra thực hiện. Một test ngắn pass không chứng minh PSNR sau 3000 epochs chắc chắn khớp tác giả.

### 14.3. Điều kiện bắt đầu formal run

- Đã khóa model recipe theo §A và §2.4; schema đã xác nhận đầy đủ giá trị.
- Mọi ASSUMED/REFERENCE_DERIVED có nguồn và giá trị cụ thể.
- Đã audit dữ liệu và chọn blur variant.
- Đã nghiệm thu bộ uv/Python/dependency lock, backend/precision/metric protocol; đã kiểm tra GPU thật trên máy sẽ chạy.
- Đã nghiệm thu history/plot/TensorBoard, partial epoch accumulator, rollback và chuyển máy; loss giảm trong pilot là tín hiệu kiểm tra, không phải bảo đảm PSNR cuối.
- Đã có full-state resume test, epoch-boundary test và checkpoint failure test.
- Environment/source/config identities được lưu.
- Output root có vòng đời phù hợp; đã đo checkpoint/eval thời gian.

### 14.4. Điều kiện hoàn thành một run

- Đủ 3000 epochs và 1.578.000 optimizer updates nếu recipe gốc không đổi.
- Đủ 15 scheduled GoPro `completed_valid` thuộc canonical lineage. Mốc `completed_invalid` giữ chẩn đoán nhưng không được tính. Đủ epoch mà thiếu mốc hợp lệ thì training đã kết thúc và protocol chưa đạt.
- Best selection đúng PSNR/tie policy.
- Final GoPro đủ năm metrics; baseline có thêm HIDE đủ năm metrics.
- Checkpoint best/latest hợp lệ, báo cáo ghi protocol và assumptions.
- Formal run có 3000 epoch history rows với counts đúng và 15 scheduled GoPro `completed_valid` rows; PNG/SVG và canonical CSV có source hashes, không duplicate hay bỏ sót; nếu history bị mất phải ghi báo cáo không đạt tiêu chí này. Baseline thêm HIDE final, không thêm HIDE curve.
- Khi sáu run hoàn tất, comparison có bảng kết quả, delta và convergence overlays đủ sáu traces, với timing missing flags nếu cần.
- Không có hidden override, missing samples hoặc fallback attention chưa khai báo.

Chất lượng gần paper được đánh giá sau khi đo; không dùng ngưỡng PSNR được bịa trước để tuyên bố reproduce thành công.

### 14.5. Gates G0–G8 trước formal

#### 14.5.1. Nghiệm thu operator và model

1. `uv sync --locked` trên GPU đích; ghi fingerprint driver/GPU/Python/Torch/CUDA/cuDNN, lock hash, code revision và numerical flags.
2. So `torch_native_unfused_rpb` GPUFP32 với oracleCPUFP64/FP32 trên local/dilated cases, rectangles, sátbiên, smallmaps; bao phủ d1/9/18/36 và head_dim16.
3. So output và gradients của input,Q,K,V,RPB,QKV weights/bias,outputprojection weights/bias; không chỉ so shape/output.
4. Threshold ban đầu của project: forward `atol=1e-5,rtol=1e-4`; gradient `atol=1e-4,rtol=1e-3` cho bounded random fixtures. Report cả maxabs/relative error và norm gradient; không coi điểm gần0 bị relativeerror lớn là kết luận duy nhất. Nếu fail, điều tra trước khi thay tolerance.
5. Chạy toàn baseline FP32 forward/backward, loss FFT và optimizer step trên crop256,batch4; kiểm tra finite loss/gradients và `requires_grad`/sharing đúng. Attention_swap cũng phải pass shape/count/one-step.
6. Chạy repeated execution và interrupt/resume so continuous trong **cùng** fingerprint; strict profile đòi tensor/state equality, không chỉ loss “gần giống”.
7. Benchmark thời gian/update, peakVRAM và checkpoint-save latency. Không suy thời gian fullrun chỉ từ theoreticalGPUFLOPS.

#### 14.5.2. Nghiệm thu metrics

- PSNR/MSE analytic tolerance1e-12 trênFP64fixtures.
- SSIM3DFP64 so independentoracle: atol1e-10.
- MS-SSIM wrapper so actual PIQFP32 golden **cùng environment**: atol≤1e-7, giữ inputs/kwargs/sourcehash. Audit FP32-vs-independentFP64 tolerance2e-5 không được dùng thay gate bắt lỗi weights/padding của wrapper.
- VIF port so haifilterengines: atol1e-9; Khi có MATLAB/Octave, đối chiếu thêm với oracle gốc của tác giả; ghi `NOT_RUN` cho phép đối chiếu này nếu công cụ chưa có. Không ghi MATLAB parity “passed” trước khi thực hiện.
- Fixtures phải có identity, constants,RGBprimarycolors,half-up thresholds,corner/channeldifferences,odd/mixedparity,anti-correlation,contrastgain,swappedreferenceorder và clipping.
- Đánh giá vài ảnh GoPro/HIDE thật bằng pipeline hoàn chỉnh trước toàn dataset; không dùng vài ảnh đó để đổi protocol theo score.

#### 14.5.3. Workload GPU thật và tài nguyên

Các gate sau bổ sung §14.5.1–14.5.2; **chưa thực hiện trên GPU đích**. Chạy riêng từng host dùng cho formal/migration, trên code thật và exact lock. Lưu tất cả reports ở `RUNS_ROOT/checks/` và `RUNS_ROOT/benchmarks/`, không dùng output benchmark như formal. Không lấy meta forward hoặc CPU fixture làm bằng chứng về GPU peak memory.

| Gate | Cách kiểm tra | Điều kiện đạt |
|---|---|---|
| G0 Environment | `uv sync --locked`, kiểm tra CPython/uv/Torch/torchvision/NumPy/PIQ, driver/GPU capability, CUDA runtime/cuDNN, flags, code/lock/data hashes; import và CUDA tensor | Đúng lock và flags; CUDA hoạt động; không cài NATTEN vào stack này. |
| G1 Operator | Oracle §14.5.1 cho local/dilated, RPB, rectangular, small-map, output + gradients; lặp deterministic | Dung sai đã nêu đạt; strict lặp tensor equality, không warn-only. |
| G2 Train thật | Baseline và cả 5 controls, từng process riêng: B=4,C=3,H=W=256, FP32; forward/loss/backward/Adam, finite outputs/gradients/states, check sharing và parameter count; kiểm tra batch cuối B=3 | Không OOM, không fallback/AMP; đúng counts/recipe; finite. |
| G3 Native inference | Eval batch1, GoPro/HIDE ảnh thật (bao phủ mọi shape unique sau padding, ít nhất ảnh lớn nhất theo diện tích và chiều, odd-size nếu có; GoPro720x1280 nếu đúng manifest); warm-up, forward, crop/clip, đủ 5 metrics; baseline cả GoPro/HIDE, controls GoPro | Không OOM, output native shape, metric finite trên ảnh test thông thường; VIF undefined/PSNR infinity xử lý đúng §12; không tile, resize hoặc giảm dilation. |
| G4 Performance | Baseline ít nhất 5 warm-up updates rồi 20 timed updates; mỗi control ít nhất 5 warm-up rồi 20 timed updates; inference từng shape đại diện warm-up rồi >=3 timed repeats; đo full eval thử trên tập GoPro/HIDE nhỏ có ID cố định và checkpoint save/load | Report raw timings, median/p95, throughput, host I/O, peak allocated/reserved, free/total device memory; không ước tính chắc chắn tổng train từ một lần forward. |
| G5 Resume | A/B cùng seed/initial state/data: chạy qua ít nhất một epoch đầy đủ và boundary; dừng tại mid-epoch, batch cuối, finalize pending, eval pending, LR milestone fixture; chạy lại đến cùng step | So data/crop, counters, LR, loss sums, weights, Adam buffers/counters, best/phase và RNG; strict requires equality trong fingerprint đã kiểm thử; không gọi exact nếu fail. |
| G6 Crash/rollback | Fault injection vào staging write/commit/pointer update, kill trước/sau checkpoint, corrupt newest; resume committed ancestor; replay | Không chọn checkpoint partial, không bỏ/lặp logical update, best và history frontier nhất quán, checksum đúng; không mất progress đã commit. |
| G7 Migration + plots | Stop source → verify bundle latest/best/pending eval + lineage/log spans → import destination → resume; đổi roots, thử workers 0/4; plot trước/sau và sau rollback | Cùng run_id, attempt mới, correct committed trajectory; giữ epoch history, GoPro scheduled rows, loss accumulators và plot provenance; khác GPU/OS fingerprint => migrated, không claim bitwise cross-host. |
| G8 Formal approval | Tổng hợp G0–G7, metric fixtures, các bài thử preflight §14.1–14.3 và fixture kiểm hợp đồng §14.4; kiểm storage, checkpoint save p95, stop grace và pilot thật | G8 tạo approval khi mọi gate bắt buộc đạt. Formal CLI xác minh approval theo §10.5. |

**Đo VRAM:** dùng `torch.cuda.synchronize()` trước/sau cửa sổ đo; reset peak stats sau warm-up nhưng vẫn tính live model/optimizer/activations. Ghi `max_memory_allocated`, `max_memory_reserved`, CUDA free/total lúc đầu/cuối và peak do process monitoring nếu có. Báo inference và training riêng; có thể đo peak cho từng phase bằng cửa sổ riêng, không cộng peak từ nhiều phases. Đo CUDA compute time bằng events riêng nếu cần; end-to-end wall time dùng monotonic clock, nêu có/không bao gồm data wait, metrics, checkpoint. Giữ dữ liệu raw và kích thước sample, dtype, batch, backend, warm-up và repetitions. Nếu OOM, report fail thay vì xóa lỗi và tự chạy cấu hình nhẹ hơn.

**Tại sao gather cần gate này:** một K (hoặc V) gather materialized `[B,H,W,9,C]` FP32 cần `B*H*W*9*C*4` bytes. Với batch1, 720×1280, C32, một tensor khoảng 1.062 GB (0.989 GiB), K+V khoảng 1.978 GiB trước QKV, logits, temporaries, parameters và autograd. Với batch4, crop256², C32, K+V khoảng 0.5625 GiB *cho một block*. Hai stage, hai orientations và nhiều attention blocks có thể giữ activations cho backward đồng thời; thực tế phụ thuộc lifetime, gather layout và implementation. Các phép tính này chỉ minh họa quy mô, không phải benchmark hay bảo đảm VRAM. Giả định GPU đủ của dự án không miễn kiểm tra.

Nếu backend naïve không đủ tài nguyên, có thể nghiên cứu query chunking/fused equivalent backend mà vẫn dùng đúng QKV, RPB, neighbors, softmax 9 keys và math; **không tự bật fallback**. Đặc tả lại backend/version, kiểm tra cả forward/backward và deterministic parity, đo peak/latency lại, cấp approval mới. Nếu đổi ngữ nghĩa attention/precision thì tạo recipe mới, không formal resume theo recipe này. Không dùng tiling ảnh để lách G3; tiling context không đồng nhất global inference. Nếu chỉ benchmark được host A thì chỉ host A có thể được phê duyệt, host B còn pending.

**Artifacts nghiệm thu:** mỗi report có gate ID, status `PASS/FAIL/NOT_RUN`, timestamp, machine/GPU, commit, model/config hash, lock hash, manifest/fixture hashes, numerical flags, command, raw metrics/tolerances/measurements và failure details. `environment_approval.json` tham chiếu từng report hash, chỉ được sinh từ kết quả chạy thật. Kết quả CPU audit tham chiếu được lưu riêng và không điền `PASS` vào gate GPU. Nếu chưa có implementation hoặc GPU, toàn bộ gate tương ứng giữ NOT_RUN.

Trạng thái tại thời điểm đặc tả: G0–G8 là `NOT_RUN` trong repo cần xây. `UNVERIFIED` là trạng thái artifact ở §8.15. Các gate có thể chạy theo từng host và ghi kết quả tách biệt. Các bài thử cross-host dùng run thử tạo ngoài `formal/`; cấp approval sau khi G8 tổng hợp kết quả, theo §10.5.

### 14.6. Số liệu audit tham chiếu

Các số dưới đây được ghi lại từ hồ sơ thiết kế. Hệ thống triển khai phải tạo lại fixtures, reports và evidence theo §8.15. Chúng không phải số đo GoPro/HIDE, kết quả GPU hoặc approval.

| Hạng mục | Số liệu audit tham chiếu | Phạm vi |
|---|---|---|
| Tham số | 3.754.105 một stage; 7.508.210 hai stage; swap bằng baseline | Torch 2.8.0+cpu |
| Shapes | 256×256, 256×320, 720×1280, 253×317 được pad | Meta forward baseline/swap |
| Boundary | 2.079.000 phép so | Công thức chỉ số so với bản dịch kernel NATTEN 0.14.6, K3…13, d1…36 |
| Attention | CPU FP32/FP64 values và gradients Q/K/V/RPB; small-map 4×7,d3 → 9×9; FP64 gradcheck nhỏ | Vectorized vs loop oracle; kèm input và projection gradients cho wrapper nhỏ |
| Metrics | 45/45 fixtures được báo cáo | Giá trị giải tích, hai filtering engines, PIQ 0.8.0; chưa đo VIF bằng MATLAB/Octave gốc |
| Lock tham chiếu | 48 external packages được báo cáo trong snapshot dependency-only | Resolve và wheel hashes ở audit cũ; không phải số package bắt buộc của root lock có CLI/dev |

#### 14.6.1. Giá trị số tham chiếu

| Fixture | Kết quả kiểm chứng |
|---|---|
| Constant error1/8 | MSEunit0.015625;PSNR18.06179973983887;MSE2551016.015625 |
| Hai ảnh error1/4 và1/16 | MeanPSNR18.06179973983887; pooled-MSE PSNR sai14.788210395975568 |
| SSIM3D hai implementationFP64 | Max absolute difference1.6653345369377348e-15 |
| PIQFP32 vs independentFP64 | Max difference5.813053355341324e-7 trên các fixtures |
| PIQFP64 vs independentFP64 | Max difference1.7763568394002505e-15 |
| PIQ None vs explicit vector weights | Difference1.2099742889404297e-5 trên fixture161×163; không được coi là cùng call |
| VIF direct2D vs separable filtering | Max difference5.839773109528323e-14 |
| VIF contrast gain | 1.172936570491485; chứng minh không clamp1 |
| VIF identity texture | 0.9999999999919058; không ép exact1 |
| VIF constant reference | Undefined, denominator0 |

### 14.7. Giới hạn cần công bố

Encoder depth/width, thứ tự Figure 2 so với phương trình, conv/bias, RPB/biên/init, crop và blur variant, mapping attention_swap và một số chi tiết dtype/metric là các lựa chọn đã khóa cho recipe này. Các lựa chọn có giả định được ghi cụ thể ở §2.4 và §A. Mức độ trùng với implementation và kết quả 32,86 dB GoPro / 30,66 dB HIDE của tác giả được đánh giá bằng thực nghiệm. Bitwise resume chỉ áp dụng trong phạm vi fingerprint đã nghiệm thu.

<a id="s15"></a>

## 15. Trình tự triển khai

| Giai đoạn | Việc cần hoàn tất | Sản phẩm bàn giao |
|---|---|---|
| 1. Đưa recipe đã khóa vào code/config | Đối chiếu architecture/equations, A01–A09, năm ablation | architecture.md, assumptions.md, reference CSV |
| 2. Environment và attention | Dựng uv/Python 3.12, resolve exact pins, lock, oracle, backend compatibility | uv.lock thật và doctor/operator reports ban đầu |
| 3. Data và metric | Manifests, paired transforms, đủ năm metrics | Audit, metric tests, evaluation fixture reports |
| 4. Model/loss | Main model và switch biến thể, tensor/parameter audit | Model audit và forward/backward checks |
| 5. Trainer/run store | State machine, history/frontier, immutable checkpoints, stop/resume | A/B parity, crash/transfer/history tests |
| 6. Pilot và nghiệm thu | Hội tụ ngắn, TensorBoard, plot loss/metric, đo throughput/VRAM/eval/save và nghiệm thu G0–G8 | Pilot curves, reports và approval khi đạt |
| 7. Baseline formal | 3000 epochs qua các phiên cần thiết | Best checkpoint, GoPro/HIDE results |
| 8. Năm ablation formal | Cùng protocol và bookkeeping | Năm GoPro results và checkpoints |
| 9. Báo cáo | So sánh 6 curves, provenance, limitations | Bảng final, epoch/eval history, PNG/SVG, reproduction_report |

Có thể phát triển data/metric và architecture song song, nhưng không chạy sáu job dài trước khi cơ chế resume được nghiệm thu. Dự án không cần một database hoặc web dashboard để đáp ứng phạm vi này.

<a id="s16"></a>

## 16. Tạo sẵn các thư mục làm việc

Đoạn lệnh Bash sau **chỉ tạo thư mục rỗng** cho repo và nơi lưu kết quả; không tạo source code, không tải dataset, không tạo run/checkpoint giả. Đổi các đường dẫn trước khi dùng. Không cần thay biến hệ thống HOME.

~~~bash
DICONAT_PROJECT_ROOT="$HOME/projects/diconat-reproduction"
DICONAT_DATA_ROOT="$HOME/datasets/diconat"
DICONAT_OUTPUT_ROOT="$HOME/experiments/diconat"

mkdir -p "$DICONAT_PROJECT_ROOT"
mkdir -p "$DICONAT_PROJECT_ROOT"/{environment/approvals,configs/model,configs/data,configs/training,configs/evaluation,configs/runtime,configs/experiments,configs/modes,configs/machines}
mkdir -p "$DICONAT_PROJECT_ROOT"/{audit,docs,references,third_party/patches,tests}
mkdir -p "$DICONAT_PROJECT_ROOT"/src/diconat/{data,models,losses,engine,evaluation,reporting,tools}
mkdir -p "$DICONAT_PROJECT_ROOT"/data/{raw,downloads,manifests,cache}
mkdir -p "$DICONAT_PROJECT_ROOT"/outputs/{smoke,pilot,formal,checks,benchmarks,comparisons,exports,transfers/incoming,transfers/outgoing}
mkdir -p "$DICONAT_DATA_ROOT"/{downloads,GOPRO_Large,HIDE}
mkdir -p "$DICONAT_OUTPUT_ROOT"/{smoke,pilot,formal,checks,benchmarks,comparisons,exports,transfers/incoming,transfers/outgoing}
~~~

Khi dùng output root ngoài repo, các thư mục outputs trong repo chỉ là khung mặc định; không ghi kết quả ở cả hai nơi. Raw data cũng chỉ có một nguồn canonical; `data/raw` là vị trí mặc định hoặc pointer, không bắt buộc sao chép bộ ảnh vào repo.

File .gitkeep ở mục 8 chỉ được tạo trong các thư mục thuộc repo cần giữ rỗng. Các thư mục run cụ thể do CLI tạo theo schema khi bắt đầu một run thật.

<a id="s17"></a>

## 17. Quy tắc vận hành và xử lý lỗi

| Hiện tượng | Cách xử lý yêu cầu của hệ thống |
|---|---|
| CUDA không khả dụng | Doctor fail; kiểm tra driver/session, không tự chuyển formal training sang CPU |
| uv sync --locked báo lỗi | Kiểm tra đúng repo commit/uv/Python/index/lock; không cài pip thêm hoặc sửa lock trong run; xử lý nhánh development |
| PIQ/Torch-native attention lỗi | Giữ pin paper, xem compatibility/patch policy; không đổi metric/backend âm thầm |
| Curve bị đứt hoặc trùng sau resume | Kiểm tra history frontier/ancestry và bundle; canonical plot lại, không dùng raw event logs hoặc điền số thiếu |
| Torch-native attention forward được nhưng backward lỗi | Chặn formal; kiểm tra backend/GPU/dtype, không đổi model để che lỗi |
| Strict deterministic không được hỗ trợ | Nêu operator/backend gây lỗi; chọn backend khác đã kiểm tra hoặc công bố chế độ không exact |
| File ảnh thiếu/hỏng | Chặn formal evaluation/training; không skip để vẫn ra số đẹp |
| Manifest/config mismatch | Từ chối resume cùng run, nêu trường khác biệt |
| latest checksum lỗi | Dùng checkpoint committed dự phòng được xác minh; ghi recovery event, không đoán file mới nhất |
| Evaluation bị dừng | Giữ `partial`; khi pending, resume chạy lại evaluation cố định, chưa cập nhật best |
| Evaluation xử lý hết nhưng có metric invalid | Commit `completed_invalid`, lưu chẩn đoán, tiếp tục training; loại khỏi best và số mốc hợp lệ |
| Source server mất SSH | Nếu tmux/job còn sống thì vẫn train; xem status trước khi tạo process thứ hai |
| Muốn trả GPU | Gửi stop, chờ checkpoint commit và process exit; detach tmux không đủ |
| Server hết thời gian không báo trước | Resume snapshot bền vững gần nhất; replay phần chưa lưu |
| Đổi đường dẫn dữ liệu khi sang WSL | Map lại roots, kiểm tra manifest hashes; không đổi sample IDs |
| Model không đạt PSNR paper | Kiểm tra assumptions/protocol, báo gap trung thực; không đổi test split hoặc chọn bằng HIDE |

### 17.1. Thông tin phải có trong báo cáo cuối

Tên paper và phạm vi tái lập; source availability; kiến trúc đã xây; assumptions; datasets/blur variant; training/evaluation protocol; sáu run và selected epochs; năm metrics; so sánh với paper và baseline; uv lock/approval/backend; resume tests; epoch/evaluation histories, loss/metric/LR plots, so sánh convergence, throughput/VRAM và GPU allocation time nếu đo; phần history/timing thiếu; giới hạn khoa học và kỹ thuật.

### 17.2. Cam kết của đặc tả

Đặc tả này cung cấp nền tảng để viết repository có thể kiểm tra và vận hành trên hai môi trường Linux đã chọn. Nó không chứng nhận rằng mô hình đã được triển khai, môi trường GPU đã được chạy thử, hoặc kết quả đã đạt paper. Các trạng thái đó phải được ghi bằng artifacts thực tế trong quá trình thực hiện.

<a id="s18"></a>

## 18. Danh mục nguồn

Các nguồn chính thức được đối chiếu ngày 02/12/2026. Chi tiết package có thể thay đổi sau ngày đó; run dùng dependency lock và artifact hashes, không tự chuyển sang “latest”.

| Mã | Nguồn | Dùng cho |
|---|---|---|
| P1 | [DiCoNAT — DOI 10.3390/electronics15225346](https://doi.org/10.3390/electronics15225346) | Bản PDF 25 trang; kiến trúc, protocol, ablation, metrics và limitations |
| T1 | [PyTorch — Previous Versions, v2.8.0](https://pytorch.org/get-started/previous-versions/#v280) | Cặp torch/torchvision và cu128 |
| T2 | [PyTorch — Reproducibility, official source](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md) | Giới hạn tái lập, RNG và deterministic operations |
| T3 | [PyTorch — Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models) | Full checkpoint và optimizer state |
| T4 | [PyTorch — C++/CUDA Extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html) | Compiler/toolkit khi build extension |
| N1 | [NATTEN — Install](https://natten.org/install/) | Binary/source install và wheel ứng viên |
| N2 | [NATTEN — Global Context](https://natten.org/context/) | Backend parallelism/deterministic trade-offs |
| N3 | [NATTEN — Official Changelog](https://github.com/SHI-Labs/NATTEN/blob/main/CHANGELOG.md) | API/RPB changes và fixes |
| N4 | [NATTEN — Backends](https://natten.org/backends/) | Điều kiện backend và phần cứng |
| W1 | [Microsoft — Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install) | Setup WSL2 |
| W2 | [Microsoft — Basic WSL Commands](https://learn.microsoft.com/en-us/windows/wsl/basic-commands) | Kiểm tra/chuyển WSL version |
| W3 | [NVIDIA — CUDA 12.8 on WSL](https://docs.nvidia.com/cuda/archive/12.8.1/wsl-user-guide/index.html) | Windows host driver và toolkit trong WSL |
| W4 | [Microsoft — Working Across File Systems](https://learn.microsoft.com/en-us/windows/wsl/filesystems) | Vị trí dữ liệu trong filesystem Linux |
| D1 | [GoPro dataset — Seungjun Nah](https://seungjunnah.github.io/Datasets/gopro.html) | Dataset chính thức, paired data và gamma variants |
| D2 | [HIDE — Human-Aware Motion Deblurring](https://github.com/joanshen0508/HA_deblur) | Nguồn HIDE của tác giả |
| U1 | [uv — Installation](https://docs.astral.sh/uv/getting-started/installation/) | Installer với version cụ thể |
| U2 | [uv — Python versions](https://docs.astral.sh/uv/concepts/python-versions/) | Managed Python và patch pin |
| U3 | [uv — Package indexes](https://docs.astral.sh/uv/concepts/indexes/) | Explicit indexes và flat wheel index |
| U4 | [uv — Locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/) | uv lock, uv sync --locked, uv run --locked |
| PY1 | [Python releases by version](https://www.python.org/doc/versions/) | Python 3.12.16 (25/10/2026), security maintenance |
| PY2 | [python-build-standalone releases](https://github.com/astral-sh/python-build-standalone/releases/tag/20261026) | CPython 3.12.16 managed build |
| L1 | [PIQ 0.8.0 release](https://pypi.org/project/piq/0.8.0/) | Metadata bản PIQ paper, cần kiểm thử stack |
| L3 | [SciPy 1.16.3](https://pypi.org/project/scipy/1.16.3/) | Version, Python compatibility |
| L4 | [Pillow 11.3.0](https://pypi.org/project/Pillow/11.3.0/) | Phiên bản decoder ảnh và metadata |
| L5 | [PyYAML 6.0.3](https://pypi.org/project/PyYAML/6.0.3/) | Release metadata |
| L6 | [tqdm 4.67.1](https://pypi.org/project/tqdm/4.67.1/) | Release metadata |
| L8 | [Matplotlib 3.10.7](https://pypi.org/project/matplotlib/3.10.7/) | Phiên bản renderer biểu đồ |
| L9 | [TensorBoard 2.20.0](https://pypi.org/project/tensorboard/2.20.0/) | Release metadata |
| L10 | [pytest 8.4.2](https://pypi.org/project/pytest/8.4.2/) | Release metadata |
| L11 | [Ruff 0.14.10](https://pypi.org/project/ruff/0.14.10/) | Release metadata |
| L12 | [setuptools 80.9.0](https://pypi.org/project/setuptools/80.9.0/) | Build dependency |
| L13 | [wheel 0.45.1](https://pypi.org/project/wheel/0.45.1/) | Build dependency |
| E2 | [NVIDIA — nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html) | Driver/GPU diagnostics |
| E3 | [tmux — Getting Started](https://github.com/tmux/tmux/wiki/Getting-Started) | Giữ phiên terminal qua SSH |

[P1]: https://doi.org/10.3390/electronics15225346
[T1]: https://pytorch.org/get-started/previous-versions/#v280
[T2]: https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md
[T3]: https://docs.pytorch.org/tutorials/beginner/saving_loading_models
[T4]: https://docs.pytorch.org/docs/stable/cpp_extension.html
[N1]: https://natten.org/install/
[N2]: https://natten.org/context/
[N3]: https://github.com/SHI-Labs/NATTEN/blob/main/CHANGELOG.md
[N4]: https://natten.org/backends/
[W1]: https://learn.microsoft.com/en-us/windows/wsl/install
[W2]: https://learn.microsoft.com/en-us/windows/wsl/basic-commands
[W3]: https://docs.nvidia.com/cuda/archive/12.8.1/wsl-user-guide/index.html
[W4]: https://learn.microsoft.com/en-us/windows/wsl/filesystems
[D1]: https://seungjunnah.github.io/Datasets/gopro.html
[D2]: https://github.com/joanshen0508/HA_deblur
[U1]: https://docs.astral.sh/uv/getting-started/installation/
[U2]: https://docs.astral.sh/uv/concepts/python-versions/
[U3]: https://docs.astral.sh/uv/concepts/indexes/
[U4]: https://docs.astral.sh/uv/concepts/projects/sync/
[PY1]: https://www.python.org/doc/versions/
[PY2]: https://github.com/astral-sh/python-build-standalone/releases/tag/20261026
[L1]: https://pypi.org/project/piq/0.8.0/
[L3]: https://pypi.org/project/scipy/1.16.3/
[L4]: https://pypi.org/project/Pillow/11.3.0/
[L5]: https://pypi.org/project/PyYAML/6.0.3/
[L6]: https://pypi.org/project/tqdm/4.67.1/
[L8]: https://pypi.org/project/matplotlib/3.10.7/
[L9]: https://pypi.org/project/tensorboard/2.20.0/
[L10]: https://pypi.org/project/pytest/8.4.2/
[L11]: https://pypi.org/project/ruff/0.14.10/
[L12]: https://pypi.org/project/setuptools/80.9.0/
[L13]: https://pypi.org/project/wheel/0.45.1/
[E2]: https://docs.nvidia.com/deploy/nvidia-smi/index.html
[E3]: https://github.com/tmux/tmux/wiki/Getting-Started

### 18.1. Hồ sơ nguồn kiến trúc và toán tử

Trong §A và §12, `P`/`D`/`R`/`A` lần lượt tương ứng `PAPER_SPECIFIED`, `DERIVED`, `REFERENCE_DERIVED`, `ASSUMED` hoặc `PROJECT_DECISION`. `DC` là paper DiCoNAT. Các mã nguồn viết tắt khác được giải thích bên dưới.

#### DC — DiCoNAT

- [Bài chính thức, DOI10.3390/electronics15225346](https://www.mdpi.com/2079-9292/15/22/5346).
- Bản PDF người dùng cung cấp: `diconat_model_paper.pdf`.
- Figure1,Figure2; §3.1–3.4/Eq.1–23; §3.5loss; §3.6training/evaluation; Table7swap; AppendixA/TableA1.

#### XY — XYDeblur, DC reference [21]

- [Official repository](https://github.com/Seowon-Ji/XYDeblur).
- Commit `6507a61a111616de96fd32020340b001453280dc`.
- [models/XYDeblur.py](https://github.com/Seowon-Ji/XYDeblur/blob/6507a61a111616de96fd32020340b001453280dc/models/XYDeblur.py): EBlock,DBlock; lines63–80depth/widths/projections.
- [models/layers.py](https://github.com/Seowon-Ji/XYDeblur/blob/6507a61a111616de96fd32020340b001453280dc/models/layers.py): BasicConv dùngnn.Conv2d,ResBlock,upsampledefaults.

#### DP — DPDC-Net, DC reference [22]

- [Publisher full text](https://www.ki-it.com/_common/do.php?a=full&aidx=47017&b=22&bidx=4248).
- DOI10.14801/jkiit.2025.23.10.185; §2.1 mô tả6repetitions; Eq.5conv-ReLU-conv-add; §3.1nhắc lại6repetitions.

#### DA — Dual Attention XYDeblur, DC reference [40]

- [Paper DOI10.1109/ACCESS.2026.3660952](https://doi.org/10.1109/ACCESS.2026.3660952).
- [Official repository](https://github.com/tlswltn8883/Dual-Attention-XYDeblur-Attention-Guided-Divide-and-Conquer-Strategy-for-Image-Deblurring).
- Commit `ee2f6cb54babd564b7e94b71494bfae71fddc7f8`.
- `models/XYDeblur.py`: EBlock,DBlock,lines61–78config,83–114rotation/fusion.
- `models/layers.py`: BasicConv/ResBlock; lưu ý `DOConv2d` tại lines19–20 khácXYplainConv.

#### DB — DeblurDiNAT, DC reference [38]

- [Paper đúng arXiv versionv5](https://arxiv.org/html/2403.13163v5).
- [Official repository](https://github.com/HanzhouLiu/DeblurDiNAT).
- Commit `134afc16837c5b14fc540bf0eef937b98e4f22d1`.
- [models/DeblurDiNAT.py](https://github.com/HanzhouLiu/DeblurDiNAT/blob/134afc16837c5b14fc540bf0eef937b98e4f22d1/models/DeblurDiNAT.py): LN14–65;DMFN117–135;TransBlock138–175;local-first250–280;biasdefaults306–313.
- [README](https://github.com/HanzhouLiu/DeblurDiNAT/blob/134afc16837c5b14fc540bf0eef937b98e4f22d1/README.md): sourceenvironmentTorch2.0/cu118/NATTEN0.14.6; không đồng nhấtvớimôi trườngDC.
- `aug.py`,`dataset.py`: preprocessingupstream; không phải bằng chứngtrainpipelineDC.

#### NA — DiNAT và NATTEN

- [DiNAT paper, DC reference39](https://arxiv.org/abs/2209.15001).
- [Official NAT/DiNAT repository](https://github.com/SHI-Labs/Neighborhood-Attention-Transformer),commit `d334f5bb0bd73cad05e5aeaf7c14cce3876a9650`.
- NATTENv0.14.6commit `3b54c76185904f3cb59a49fff7bc044e4513d106`.
- [natten2d.py](https://github.com/SHI-Labs/NATTEN/blob/3b54c76185904f3cb59a49fff7bc044e4513d106/src/natten/natten2d.py): QKV/RPB/proj/defaults và small-map wrapper.
- [natten_commons.cuh](https://github.com/SHI-Labs/NATTEN/blob/3b54c76185904f3cb59a49fff7bc044e4513d106/src/natten/csrc/cuda/natten_commons.cuh): `get_window_start`,`get_pb_start`,shapeconstraints.
- [CPUQKRPBkernel](https://github.com/SHI-Labs/NATTEN/blob/3b54c76185904f3cb59a49fff7bc044e4513d106/src/natten/csrc/cpu/natten2dqkrpb_cpu_kernel.cpp): neighbororder/RPBindex.
- [CUDAQKRPBkernel](https://github.com/SHI-Labs/NATTEN/blob/3b54c76185904f3cb59a49fff7bc044e4513d106/src/natten/csrc/cuda/natten2dqkrpb_cuda_kernel.cu): RPBbackwardatomicaddition.
- [NATTENchangelog đã pin](https://github.com/SHI-Labs/NATTEN/blob/39375ea1d2f3b1bb284315fa5f79f6ecbebb6382/CHANGELOG.md): 0.20bỏRPB/unfusedQK/QKRPB/AV; FNA0.17RPBforward-only không đủ trainRPB.

#### PT — PyTorch 2.8

- [Convinitialization source](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/conv.py).
- [Linearinitialization source](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/linear.py).
- [Adam2.8](https://docs.pytorch.org/docs/2.8/generated/torch.optim.Adam.html).
- [Deterministic algorithms2.8](https://docs.pytorch.org/docs/2.8/generated/torch.use_deterministic_algorithms.html).
- [Reproducibility2.8](https://docs.pytorch.org/docs/2.8/notes/randomness.html).
- [CUDAsemantics2.8](https://docs.pytorch.org/docs/2.8/notes/cuda.html).
- [NVIDIAcuBLAS12.8reproducibility](https://docs.nvidia.com/cuda/archive/12.8.0/cublas/index.html#results-reproducibility).
- [CUDAonWSLguide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

#### GP — GoPro tác giả

- [Officialdataset](https://seungjunnah.github.io/Datasets/gopro.html).
- [OfficialPyTorchoptions](https://github.com/SeungjunNah/DeepDeblur-PyTorch/blob/e92dc7c3337127887da617ffe819b49cb022fd81/src/option.py),commit `e92dc7c3337127887da617ffe819b49cb022fd81`.
- [OfficialPyTorchloader](https://github.com/SeungjunNah/DeepDeblur-PyTorch/blob/e92dc7c3337127887da617ffe819b49cb022fd81/src/data/gopro_large.py).
- [OriginalTorch7opts](https://github.com/SeungjunNah/DeepDeblur_release/blob/master/code/opts.lua) và [variantmapping](https://github.com/SeungjunNah/DeepDeblur_release/blob/master/code/data.lua).

#### SSIM / PIQ / VIF

- [SSIM tác giả](https://www.cns.nyu.edu/~lcv/ssim/) và [reference code ssim_index.m](https://www.cns.nyu.edu/~lcv/ssim/ssim_index.m), DC reference[56], dùng để bổ sung K1/K2; quy ước3D lấy DC.
- [PIQMS-SSIMv0.8.0](https://github.com/photosynthesis-team/piq/blob/v0.8.0/piq/ms_ssim.py) và [SSIMhelperv0.8.0](https://github.com/photosynthesis-team/piq/blob/v0.8.0/piq/ssim.py).
- PIQcommit `9948a52fc09ac5f7fb3618ce64b7086f5c3109da`.
- [VIF authorpage](https://live.ece.utexas.edu/research/Quality/VIF.htm) và [authorcodeZIP](https://live.ece.utexas.edu/research/Quality/vifp_release.zip).
- VIFZIP SHA256 `2414eac18ad64dcb308787fc3299b5512d93cffa534c6af9ffa73321ddc4dd65`.
- `vifp_release/vifp_mscale.m` SHA256 `0fd55a75c742845157e292ad505a27f2415c3bf78452982d1a81c7eadb24eac1`.

<a id="app-a"></a>

## Phụ lục A. Kiến trúc và khởi tạo đầy đủ

### A.1. Những ràng buộc giữ nguyên từ DiCoNAT

| Trường | Giá trị | Nguồn |
|---|---|---|
| Số stage baseline | 2; topology giống nhau, parameters độc lập | P: DC §3.1–3.3 |
| Số orientation trong một stage | Native và quay 90° CCW | P: DC §3.2 |
| Chia sẻ parameters | Một encoder và một decoder được gọi lại cho hai orientation trong stage | P: DC §3.1, Eq. (5)–(17) |
| Weights của encoder và decoder | Hai bộ tham số riêng | P: DC §3.1 |
| Bottleneck | 128 channels, H/4×W/4 khi H,W chia hết cho 4 | P: DC §3.3 |
| Bottleneck fusion | Cộng native với inverse-rotated deepest feature; không concat, không chia 2 | P: DC Eq. (8) |
| Encoder skips | Riêng theo branch; concatenation với feature decoder cùng resolution | P: DC Eq. (10),(11),(15),(16) |
| Stage output | Input stage + native residual + inverse-rotated companion residual | P: DC Eq. (18) |
| Supervision | Chỉ output stage cuối | P: DC §3.3, §3.5 |
| Decoder channels deep→shallow | 128,64,32 | P: DC Table A1 |
| Decoder blocks deep→shallow | 8,6,4 | P: DC §3.4, Table A1 |
| Heads deep→shallow | 8,4,2 | P: DC Table A1 |
| Neighborhood | 3×3 | P: DC §3.4 |
| Dilated spacing deep→shallow | 9,18,36; xen kẽ local dilation1 | P: DC Table A1 |
| DMFN expansion | C→2C→split(C,C)→multiply→C | P: DC Eq. (20)–(22) |
| Downsample | Hai convolution k3/s2/p1, zero padding | P: DC §3.6.3; `nn.Conv2d` là lựa chọn R/A ở §A.2 |
| Train | GoPro, crop256, batch4, FP32, AMP off, seed100, 3000 epochs | P: DC §3.6.3 |

Không thêm shallow refinement, LGFF, multi-scale feature fusion, classifier head, LayerScale hoặc DropPath từ các model tham khảo. Những lớp ấy không xuất hiện trong routing DiCoNAT đã mô tả.

Quy ước forward của một stage, với `rot(t,k) = torch.rot90(t, k=k, dims=(-2,-1))` và `k=1` cho baseline, `k=0` cho `rotation0`:

~~~text
(n1, n2, n3) = encoder(x)
(r1, r2, r3) = encoder(rot(x, k))
if bottleneck_fusion:
    b_native = n3 + rot(r3, -k)
    b_rotated = rot(b_native, k)
else:
    b_native, b_rotated = n3, r3
delta_native = decoder(b_native, n1, n2)
delta_rotated = decoder(b_rotated, r1, r2)
return (x + delta_native) + rot(delta_rotated, -k)
~~~

Factory tạo một cặp module encoder/decoder cho mỗi stage. Cascade áp dụng các stage theo thứ tự tạo module. Mỗi stage nhận output FP32 của stage trước và convolution/attention giữ kích thước theo bảng §A.5. `one_stage` dừng sau stage đầu. `attention_swap` thay allocation hai stack theo §A.6 và giữ routing trên.

### A.2. A01, A03, A05 — Encoder, ResBlock và routing convolutions

#### A.2.1. Cấu hình được chốt

Quy ước mọi Conv2d trong bảng dùng `dilation=1`, `groups=1`, `padding_mode="zeros"`, trừ depthwise DMFN được mô tả riêng. ReLU dùng `inplace=False` để tránh ghi đè tensor tham chiếu; lựa chọn này không thêm tham số.

| Vị trí | Lớp và thông số đầy đủ | Activation sau lớp | Nguồn/độ chắc chắn |
|---|---|---|---|
| Stem | Conv2d 3→32, k3×3, s1, p1, bias=True | ReLU | R: XY `EBlock`, DA `EBlock`; DiCoNAT chưa công bố k/bias/activation stem |
| Encoder level1 | 6 ResBlock, C32 | Theo định nghĩa ResBlock | R: XY/DA `num_res_ENC=6`, DP §2.1; C32 chưa được DC xác nhận trực tiếp |
| Down1 | Conv2d 32→64, k3×3, s2, p1, bias=True | ReLU | P: DC k/s/p; R: XY/DA channels/bias/activation |
| Encoder level2 | 6 ResBlock, C64 | Theo định nghĩa ResBlock | R: XY/DA/DP |
| Down2 | Conv2d 64→128, k3×3, s2, p1, bias=True | ReLU | P: DC k/s/p và deepest128; R: XY/DA phần còn lại |
| Encoder level3 | 6 ResBlock, C128 | Theo định nghĩa ResBlock | P: DC C128; R: XY/DA/DP depth |
| Up3→2 | ConvTranspose2d 128→64, k4×4, s2, p1, output_padding=0, dilation1, groups1, bias=True | ReLU | R: XY/DA upsampling; DC chỉ xác nhận transposed convolution |
| Skip projection C2 | Conv2d 128→64, k1×1, s1, p0, bias=True | **Không** | R: XY/DA k/channels/bias; A: giữ tuyến tính theo cách DC định nghĩa C trong Eq. (10),(15) |
| Up2→1 | ConvTranspose2d 64→32, k4×4, s2, p1, output_padding=0, dilation1, groups1, bias=True | ReLU | R: XY/DA |
| Skip projection C1 | Conv2d 64→32, k1×1, s1, p0, bias=True | **Không** | R: XY/DA k/channels/bias; A: tuyến tính theo Eq. (11),(16) |
| Output residual | Conv2d 32→3, k3×3, s1, p1, bias=True | **Không** | R: XY/DA; phù hợp signed residual trong DC Eq. (12),(17),(18) |

**Các quyết định diễn giải cần ghi vào assumption log:**

- XY/DA có ReLU sau skip projection; cấu hình này giữ kernel/channels/bias, nhưng không lấy ReLU đó vì ưu tiên toán tử convolution C của DiCoNAT. DC chưa xác nhận riêng `skip_activation=False`.
- Stem/down thuộc toán tử encoder E; upsampling thuộc ψ. ReLU ở các vị trí này là lựa chọn theo nguồn tham khảo, không phải giá trị DC nêu trực tiếp.
- Dùng **Conv2d thông thường**, có nguồn ở XY. DA thay một số convolution bằng DOConv2d; không đưa DOConv vào DiCoNAT khi paper không công bố việc đó. Đây là khác biệt tham số hóa và initialization thực sự.
- Không suy số block bằng cách đếm các biểu tượng khối trong Figure 1. Hình chỉ biểu diễn các level.

#### A.2.2. ResBlock đầy đủ

Với (x\in\mathbb{R}^{B\times C\times H\times W}):

\[
\operatorname{ResBlock}(x)=x+\operatorname{Conv}_{3\times3}^{(2)}\bigl(\operatorname{ReLU}(\operatorname{Conv}_{3\times3}^{(1)}(x))\bigr).
\]

| Thứ tự | Lớp | Shape vào→ra | Bias | Nguồn |
|---|---|---|---|---|
| 1 | Conv2d k3/s1/p1 | B,C,H,W → B,C,H,W | True | R: XY; DC Figure2 chỉ rõ convolution stride1 |
| 2 | ReLU | Giữ shape | Không có | P: DC Figure2 |
| 3 | Conv2d k3/s1/p1 | Giữ shape | True | R: XY |
| 4 | Cộng input ban đầu | Giữ shape | Không có | P: DC Figure2 |

Không activation sau phép cộng; không BatchNorm; không residual scaling. ResBlock của DeblurDiNAT dùng LeakyReLU và có activation sau cộng, nên không được chép nguyên vào vị trí này.

Tham số mỗi block: (18C^2+2C). Với C32/64/128: **18.496 / 73.856 / 295.168**.

### A.3. A02, A03 — Một DiNAT block hoàn chỉnh

#### A.3.1. Thứ tự thực thi

\[
U=\mathrm{LN}_1(X),\qquad
T=X+\mathrm{NA}_{d}(U)\odot\sigma\bigl(\mathrm{Conv1D}(\mathrm{GAP}(U))\bigr),
\]

\[
Y=T+\mathrm{DMFN}(\mathrm{LN}_2(T)).
\]

**Chốt attention + channel gate trước DMFN.** Nguồn chính: DC Eq. (19)–(22); DB `TransBlock.forward` cũng thực hiện đúng thứ tự này. Figure 2 của DC vẫn là xung đột tài liệu chưa có đính chính. Không làm cho thứ tự block thay đổi theo backend hoặc config runtime.

#### A.3.2. LayerNorm

| Thuộc tính | Giá trị | Nguồn |
|---|---|---|
| Số LayerNorm/block | 2 vị trí, parameters độc lập | P: DC Eq. (19),(20) cho hai vị trí; R: DB cho parameters độc lập |
| Axes | Chỉ C tại từng pixel; không normalize H/W/batch | R: DB `WithBias_LayerNorm` |
| Layout tính | NCHW→NHWC, hoặc B,HW,C; channel là chiều cuối | R: DB |
| Mean | Mean trên C | R: DB |
| Variance | Population variance, `unbiased=False` | R: DB |
| Epsilon | `1e-5` nằm **trong** sqrt | R: DB |
| Affine | Gamma[C] trainable, beta[C] trainable | R: DB |
| Initialization | Gamma=1, beta=0 | R: DB |
| Implementation chốt | Mean/variance và phép toán explicit theo custom LN DB | A: tránh âm thầm đổi đường reduction bằng fused LayerNorm |

\[
\mathrm{LN}(x)_c=\gamma_c\frac{x_c-\mu_C}{\sqrt{\mathrm{Var}_C(x)+10^{-5}}}+\beta_c.
\]

`nn.LayerNorm(C, eps=1e-5, elementwise_affine=True, bias=True)` có cùng công thức trên layout phù hợp; không mặc nhiên coi hai implementation bitwise giống nhau. Không dùng BiasFree LayerNorm, RMSNorm hoặc GroupNorm thay thế.

#### A.3.3. Channel gate

1. Nhận **U=LN1(X)**, cùng tensor đã normalize đưa vào attention.
2. Spatial mean trên H,W: B,C,H,W → B,C,1,1.
3. Reshape thành B,1,C.
4. `Conv1d(1,1,kernel_size=3,stride=1,padding=1,dilation=1,groups=1,bias=False)`.
5. Sigmoid, reshape B,C,1,1, broadcast để nhân attention output.

Conv1D chạy trên **trục channel C** với zero padding hai đầu. Kernel cố định 3. Gate có đúng **3 weights/block** và không có bias. Nguồn R: DB `TransBlock` và §3.2 của paper DB.

Implementation dùng `mean` explicit cho GAP. Torch2.8 cũng xử lý AdaptiveAvgPool2d đầu ra1×1 qua spatial mean ở đường nonquantized. Gate không dùng chung weights với block khác hoặc stage khác.

#### A.3.4. DMFN

| Thứ tự | Lớp | Shape | Thông số |
|---|---|---|---|
| 1 | Input pointwise Conv2d | B,C,H,W→B,2C,H,W | k1/s1/p0, groups1, bias=False |
| 2 | Depthwise Conv2d | B,2C,H,W→B,2C,H,W | k3/s1/p1, dilation1, groups=2C, zero padding, bias=False |
| 3 | Split channels | B,2C,H,W→hai tensor B,C,H,W | Nửa đầu và nửa sau theo thứ tự channels |
| 4 | Elementwise product | B,C,H,W | `first_half * second_half` |
| 5 | Output pointwise Conv2d | B,C,H,W→B,C,H,W | k1/s1/p0, groups1, bias=False |

Cấu trúc/expansion/depthwise k3 là P: DC. Bias=False và các defaults còn lại là R: DB `DMFN`, với outer bias=False. Không có GELU/ReLU/sigmoid trong DMFN. Không nhập `GDFN` có GELU từ cùng file nguồn.

### A.4. A04 — Neighborhood attention, RPB và biên

#### A.4.1. Projection và attention score

Nguồn R: DB gọi `NeighborhoodAttention2D` không override bias/dropout/scale; NA 0.14.6 xác định defaults tương ứng.

| Trường | Giá trị chốt |
|---|---|
| Tensor vào NA | NHWC, là normalized feature U |
| QKV | `Linear(C,3C,bias=True)`; thứ tự Q,K,V |
| Layout Q/K/V | B,heads,H,W,head_dim |
| Head dimension | 16 ở cả ba level — D từ DC Table A1 |
| Scaling | Nhân Q với `16**-0.5 = 0.25` trước dot product |
| Neighborhood | 9 keys/query, row-major; window stride1 |
| Logits | `(0.25*q)·k + relative_position_bias` |
| Softmax | Trên 9 neighbors |
| Weighted values | Tổng `softmax(logits)*V` theo neighbors |
| Output projection | `Linear(C,C,bias=True)` sau ghép heads |
| Attention/projection dropout | 0.0 / 0.0 |
| RPB | True, trainable, riêng từng block |
| RPB tensor | `[heads,5,5]`, vì `2*kernel-1=5` |
| Causal mask / positional embedding khác | Không |

Không scale RPB cùng QK. Không đổi thành cosine attention, global attention hoặc window partition kiểu Swin. Pointwise Linear tương đương Conv1×1 về dạng ánh xạ khi map weights đúng, nhưng dự án khóa `Linear` và layout trên để cố định initialization/state keys.

#### A.4.2. Trình tự local/dilated

| Resolution | Channels | Heads | Số block | Dilation theo thứ tự thực thi |
|---|---:|---:|---:|---|
| H/4×W/4 | 128 | 8 | 8 | `[1,9,1,9,1,9,1,9]` |
| H/2×W/2 | 64 | 4 | 6 | `[1,18,1,18,1,18]` |
| H×W | 32 | 2 | 4 | `[1,36,1,36]` |

Số block/heads/dilation là P: DC. **Local-first** là R: DB và DiNAT official presets. DiCoNAT chỉ công bố alternating/equal counts, không công bố riêng first block.

#### A.4.3. Công thức lấy mẫu sát biên

Đây là ngữ nghĩa của **NATTEN 0.14.6**. DC §3.6.3 giao boundary cho attention implementation; protocol khóa ngữ nghĩa theo nguồn này.

Xét một trục có length L, query i, kernel K=3, dilation d. Sau xử lý small map ở §A.4.4, có L≥Kd. Đặt:

\[
r=(K-1)/2,\quad m=i\bmod d,\quad t=\lfloor i/d\rfloor,
\]

\[
n=\left\lfloor\frac{L-1-m}{d}\right\rfloor+1,\qquad
u=\min\bigl(\max(t-r,0),n-K\bigr).
\]

Ba vị trí key là:

\[
j_a=m+d(u+a),\qquad a=0,1,2.
\]

Đây là cửa sổ trong dãy tọa độ **cùng residue modulo d** với query. Window được dịch vào trong biên nhưng giữ residue. Không clamp từng neighbor độc lập; không dùng wrap-around; không reflect các neighbor; không mask làm số key/query giảm đi.

Ví dụ L=10,d=3:

| Query i | Keys | Offset theo đơn vị dilation |
|---:|---|---|
| 0 | `[0,3,6]` | `[0,1,2]` |
| 4 | `[1,4,7]` | `[-1,0,1]` |
| 8 | `[2,5,8]` | `[-2,-1,0]` |
| 9 | `[3,6,9]` | `[-2,-1,0]` |

Với ảnh chữ nhật, áp dụng **độc lập** cho trục H và trục W, sau đó lấy tích Descartes của hai tập keys. Duyệt row trước, column sau để tạo 9 neighbors. H và W không cần chia hết cho d. Nhánh quay đổi H,W nhưng không đổi quy tắc.

#### A.4.4. Feature map quá nhỏ

Khóa theo wrapper NA 0.14.6:

\[
H'=\max(H,3d),\qquad W'=\max(W,3d).
\]

- Zero-pad **bottom/right** trên input NHWC của attention, **trước QKV projection**.
- Không thêm attention mask để loại padded tokens.
- Vì QKV có bias, input padding0 không có nghĩa K/V padding đều0.
- Chạy attention trên H'×W', crop kết quả về H×W, rồi mới chạy output projection.
- Không giảm dilation và không giảm kernel để tránh lỗi kích thước.
- Điều kiện này là **3d**, không phải `2d+1`.
- Gate vẫn lấy GAP của normalized feature chưa pad; small-map padding chỉ thuộc attention submodule.

Crop256 có maps64/128/256 và các ngưỡng3d=27/54/108: không cần padding attention. Small-map test4×7,d3 phải pad thành9×9. Padding attention này khác padding reflection của ảnh đầu vào inference ở §6.6.

#### A.4.5. Index RPB

Với key (j_a) của một trục:

\[
p_a=(K-1)+\frac{j_a-i}{d}=(K-1)+u-t+a.
\]

Tra `rpb[head,p_row,p_col]`. Dấu là **key−query**, offset tính bằng bước dilation, không phải raw pixel offset. Với K3, index luôn0…4. Local và dilated block có RPB tensor cùng kích thước nhưng parameters riêng.

#### A.4.6. Backend/adapter được chọn

**Backend khóa cho bản triển khai đầu:** `torch_native_unfused_rpb`, PyTorch2.8 eager FP32; QKV/Linear, `index_select`/gather, dot product, softmax, weighted sum và trainable RPB. Không cài NATTEN trong lock môi trường này. Các index integer được tạo theo §A.4.3–A.4.5 và có thể cache bằng khóa `(H,W,K,d,device)`; cache không phải trainable parameter và không làm thay đổi toán tử.

Lý do lựa chọn:

- NA0.14.6 là **nguồn ngữ nghĩa**, không có bằng chứng wheel Torch2.0/CUDA11.8 của nguồn chạy được trên Torch2.8/CUDA12.8.
- RPB backward CUDA của NA0.14.6 dùng atomic addition; chỉ bật deterministic flag PyTorch không tự sửa custom kernel đó.
- NATTEN từ0.20 đã bỏ RPB trong API mới; không dùng0.21.x như thay thế trực tiếp rồi bỏ/freeze RPB.
- Pure PyTorch cho phép dùng các đường index/gather deterministic của Torch2.8. Toàn graph vẫn phải pass GPU tests; hiện chưa có bằng chứng thực nghiệm trên GPU người dùng.

Backend này là quyết định A, giữ semantics R. Không có cam kết tốc độ train. Backend tối ưu sau này chỉ được nhận làm cùng model khi giữ QKV/bias/RPB/scale/padding/indexing và vượt toàn bộ tests tương đương. Thay backend giữa một strict-resume run là thay execution protocol.

### A.5. Bảng kiến trúc một stage và số tham số

Ký hiệu tensor là **B,C,H,W**; H,W đã chia hết cho4. Bảng mô tả một đường encoder/decoder theo thứ tự và các bước fusion. Companion branch **gọi lại chính các module này**, không tạo bản sao parameters. Mỗi hàng stack được khai triển bởi bảng nội bộ ResBlock (§A.2.2) hoặc DiNAT (§A.3–A.4); vì vậy không có lớp ẩn trong ký hiệu “×N”.

| Thứ tự / module | Shape vào→ra | Số lượng | Cấu hình | Params một stage | Nguồn |
|---|---|---:|---|---:|---|
| 1 `encoder.stem` | B,3,H,W→B,32,H,W | 1 | Conv3/s1/p1/bias + ReLU | 896 | R:XY/DA |
| 2 `encoder.level1` | B,32,H,W→cùng shape | 6 ResBlock | Mỗi block2Conv3, ReLU giữa | 110.976 | R:XY/DA/DP; P:DC block order |
| 3 `encoder.down1` | B,32,H,W→B,64,H/2,W/2 | 1 | Conv3/s2/p1/bias + ReLU | 18.496 | P+R |
| 4 `encoder.level2` | B,64,H/2,W/2→cùng shape | 6 ResBlock | Như §A.2.2 | 443.136 | R:XY/DA/DP |
| 5 `encoder.down2` | B,64,H/2,W/2→B,128,H/4,W/4 | 1 | Conv3/s2/p1/bias + ReLU | 73.856 | P+R |
| 6 `encoder.level3` | B,128,H/4,W/4→cùng shape | 6 ResBlock | Như §A.2.2 | 1.771.008 | P:C128; R:depth |
| 7 companion encoder | B,3,W,H→ba companion features | Gọi lại1–6 | Rot90 trước encoder; shared objects | **0 thêm** | P:DC |
| 8 bottleneck sum | Hai B,128,H/4,W/4→một tensor cùng shape | 1 | Native + inverse-rotated companion | 0 | P:Eq8 |
| 9 `decoder.level3` | B,128,H/4,W/4→cùng shape | 8 DiNAT | heads8, dilation1/9 | 945.752 | P+R:DC/DB/NA |
| 10 `decoder.up3_to_2` | B,128,H/4,W/4→B,64,H/2,W/2 | 1 | ConvTranspose4/s2/p1/op0/bias + ReLU | 131.136 | R:XY/DA |
| 11 concat skip2 | Hai B,64,H/2,W/2→B,128,H/2,W/2 | 1 | `[decoder_up,encoder_skip]` theo channel | 0 | P:Eq10; thứ tự trong bracket theo equation |
| 12 `decoder.skip2_projection` | B,128,H/2,W/2→B,64,H/2,W/2 | 1 | Conv1/s1/p0/bias, linear | 8.256 | R:XY/DA; A:noactivation |
| 13 `decoder.level2` | B,64,H/2,W/2→cùng shape | 6 DiNAT | heads4, dilation1/18 | 182.634 | P+R |
| 14 `decoder.up2_to_1` | B,64,H/2,W/2→B,32,H,W | 1 | ConvTranspose4/s2/p1/op0/bias + ReLU | 32.800 | R:XY/DA |
| 15 concat skip1 | Hai B,32,H,W→B,64,H,W | 1 | `[decoder_up,encoder_skip]` | 0 | P:Eq11 |
| 16 `decoder.skip1_projection` | B,64,H,W→B,32,H,W | 1 | Conv1/s1/p0/bias, linear | 2.080 | R+A |
| 17 `decoder.level1` | B,32,H,W→cùng shape | 4 DiNAT | heads2, dilation1/36 | 32.212 | P+R |
| 18 `decoder.output` | B,32,H,W→B,3,H,W | 1 | Conv3/s1/p1/bias, linear | 867 | R:XY/DA; P:residualRGB |
| 19 companion decoder | B,128,W/4,H/4→B,3,W,H | Gọi lại9–18 | Rotated fused bottleneck + companion skips | **0 thêm** | P:Eq13–17 |
| 20 stage sum | Ba B,3,H,W→B,3,H,W | 1 | Input + native residual + inverse companion residual | 0 | P:Eq18 |
| **Tổng** | | | | **3.754.105** | D + đã đếm bằng PyTorch |

Để cố định thứ tự cộng FP32, implementation chọn `(input + native_residual) + inverse_companion_residual`; đây là A về số học, không phải phép nhóm tác giả công bố. Fusion bottleneck dùng native ở toán hạng trái. Stage2 nhận output stage1 chưa clamp.

#### A.5.1. Bảng nội bộ DiNAT theo từng width

| Lớp | Công thức params | C32,h2 | C64,h4 | C128,h8 |
|---|---:|---:|---:|---:|
| LN1 | 2C | 64 | 128 | 256 |
| QKV Linear + bias | 3C²+3C | 3.168 | 12.480 | 49.536 |
| RPB | 25h | 50 | 100 | 200 |
| Attention output Linear+bias | C²+C | 1.056 | 4.160 | 16.512 |
| Channel Conv1D | 3 | 3 | 3 | 3 |
| LN2 | 2C | 64 | 128 | 256 |
| DMFN input PW | 2C² | 2.048 | 8.192 | 32.768 |
| DMFN DW3×3 | 18C | 576 | 1.152 | 2.304 |
| DMFN output PW | C² | 1.024 | 4.096 | 16.384 |
| **Một block** | **7C²+26C+25h+3** | **8.053** | **30.439** | **118.219** |
| Blocks/level | | 4 | 6 | 8 |
| **Stack/level** | | **32.212** | **182.634** | **945.752** |

Không cộng FLOPs, activation memory, optimizer state hoặc cached integer indices vào trainable parameter count.

#### A.5.2. Đối chiếu tổng

| Nhóm | Params/stage |
|---|---:|
| Stem + downsample | 93.248 |
| 18 ResBlocks encoder | 2.325.120 |
| 18 DiNAT blocks decoder | 1.160.598 |
| Hai transposed convolutions | 163.936 |
| Hai skip projections | 10.336 |
| Residual RGB projection | 867 |
| **Một stage** | **3.754.105** |
| **Hai stage độc lập** | **7.508.210** |

Encoder baseline:2.418.368; decoder:1.335.737. Sai khác so mốc danh nghĩa7.500.000 là8.210, khoảng0,1095%; phù hợp cách báo cáo một chữ số thập phân theo triệu. Không nhân thêm2 vì hai orientation dùng chung parameters. Một-stage ablation có3.754.105.

#### A.5.3. Kiểm tra shape

| Điểm | Crop256×256 | Rectangle256×320 | Native720×1280 |
|---|---|---|---|
| Input | B,3,256,256 | B,3,256,320 | B,3,720,1280 |
| E1 | B,32,256,256 | B,32,256,320 | B,32,720,1280 |
| E2 | B,64,128,128 | B,64,128,160 | B,64,360,640 |
| E3 / fused B | B,128,64,64 | B,128,64,80 | B,128,180,320 |
| D3 | B,128,64,64 | B,128,64,80 | B,128,180,320 |
| Up3→2 / skip2 | B,64,128,128 | B,64,128,160 | B,64,360,640 |
| Concat2 | B,128,128,128 | B,128,128,160 | B,128,360,640 |
| Project2 / D2 | B,64,128,128 | B,64,128,160 | B,64,360,640 |
| Up2→1 / skip1 | B,32,256,256 | B,32,256,320 | B,32,720,1280 |
| Concat1 | B,64,256,256 | B,64,256,320 | B,64,720,1280 |
| Project1 / D1 | B,32,256,256 | B,32,256,320 | B,32,720,1280 |
| Residual / stage output | B,3,256,256 | B,3,256,320 | B,3,720,1280 |

Companion branch đổi chỗ mọi H,W. Với256×320, companion bottleneck là B,128,80,64; inverse-rotate trả về B,128,64,80 trước cộng. Input253×317 pad thành256×320, qua đủ hai stage, rồi crop về253×317. Dùng các shape này làm fixtures cho baseline và attention_swap. Meta forward xác minh graph/shape; numerical forward được nghiệm thu theo §14.

### A.6. A08 — Kiến trúc attention_swap được chốt

Table7 DC chỉ công bố “encoder DiNAT / decoder ResBlock”; chưa công bố depths/heads/projection cụ thể. Dự án chọn **di chuyển toàn bộ stack tại cùng resolution**, nhãn A, để kiểm tra allocation và giữ tổng số từng loại block cùng tổng params.

| Level / resolution | Baseline encoder | Baseline decoder | Swap encoder | Swap decoder | Heads/dilation của attention |
|---|---|---|---|---|---|
| L1 / H×W,C32 | 6ResBlock | 4DiNAT | **4DiNAT** | **6ResBlock** | heads2, `[1,36,1,36]` |
| L2 / H/2×W/2,C64 | 6ResBlock | 6DiNAT | **6DiNAT** | **6ResBlock** | heads4, `[1,18,1,18,1,18]` |
| L3 / H/4×W/4,C128 | 6ResBlock | 8DiNAT | **8DiNAT** | **6ResBlock** | heads8, `[1,9,1,9,1,9,1,9]` |

#### A.6.1. Bảng encoder swap theo thứ tự

| Module | Shape | Params/stage |
|---|---|---:|
| Stem Conv3 + ReLU | B,3,H,W→B,32,H,W | 896 |
| 4DiNAT C32,h2 | Giữ shape | 32.212 |
| Down Conv3/s2 + ReLU | B,32,H,W→B,64,H/2,W/2 | 18.496 |
| 6DiNAT C64,h4 | Giữ shape | 182.634 |
| Down Conv3/s2 + ReLU | B,64,H/2,W/2→B,128,H/4,W/4 | 73.856 |
| 8DiNAT C128,h8 | Giữ shape | 945.752 |
| **Encoder swap** | | **1.253.846** |

#### A.6.2. Bảng decoder swap theo thứ tự

| Module | Shape | Params/stage |
|---|---|---:|
| 6ResBlock C128 | B,128,H/4,W/4→cùng shape | 1.771.008 |
| Up4/s2 + ReLU | →B,64,H/2,W/2 | 131.136 |
| Concat skip2 + linear Conv1 | B,128,H/2,W/2→B,64,H/2,W/2 | 8.256 |
| 6ResBlock C64 | Giữ shape | 443.136 |
| Up4/s2 + ReLU | →B,32,H,W | 32.800 |
| Concat skip1 + linear Conv1 | B,64,H,W→B,32,H,W | 2.080 |
| 6ResBlock C32 | Giữ shape | 110.976 |
| Linear Conv3 residualRGB | →B,3,H,W | 867 |
| **Decoder swap** | | **2.500.259** |

Tổng vẫn3.754.105/stage,7.508.210/two-stage. Giữ nguyên mọi stem/down/up/skip/output projection, activation ngoài stack, rotation, sharing, bottleneck sum, losses và training budget. Không thay từng ResBlock bằng một DiNAT theo tỷ lệ1:1 vì sẽ đổi số lượng từng loại block. Cấu hình này là phép thử allocation có kiểm soát; chưa chứng minh giống mapping tác giả Table7.

#### A.6.3. Bốn ablation còn lại

| ID | Thay đổi duy nhất | Tổng params |
|---|---|---:|
| `rotation0` | Rotation/inverse thành identity; vẫn hai branches, shared modules, bottleneck sum, residual sum, hai stages | 7.508.210 |
| `one_stage` | Chỉ một stage, train riêng từ đầu | 3.754.105 |
| `no_bottleneck` | Mỗi decoder dùng deepest encoder feature của branch mình; bỏ cross-orientation bottleneck sum | 7.508.210 |
| `no_fft` | λFFT=0, kiến trúc giữ nguyên | 7.508.210 |

Không lấy checkpoint baseline rồi tắt thành phần để thay cho train ablation. Mỗi run có config hash và initialization record riêng, cùng paper training protocol.

### A.7. A09-I — Khởi tạo theo từng loại lớp

Paper không công bố initializer. Dự án lấy behavior construction của các nguồn đã pin, dùng **PyTorch2.8.0** thay vì nói mơ hồ “PyTorch defaults”.

| Loại lớp | Weights | Bias / affine | Nguồn |
|---|---|---|---|
| Conv2d stem/down/ResBlock/skip/output | `reset_parameters()` Torch2.8: Kaiming uniform với a=√5 | Nếu bias=True: uniform cùng bound fan-in | R:XY construction + PT |
| ConvTranspose2d up | `reset_parameters()` Torch2.8 với weight layout thực của ConvTranspose | Bias uniform theo fan-in tính từ weight tensor | R:XY/DA + PT |
| Conv1d channel gate | Kaiming uniform a=√5 | Không bias | R:DB + PT |
| DMFN PW/DW/PW | Kaiming uniform a=√5 từng Conv2d | Cả ba bias=False | R:DB + PT |
| Attention QKV Linear | Kaiming uniform a=√5 | Bias uniform; **không ép0** | R:NA + PT |
| Attention output Linear | Kaiming uniform a=√5 | Bias uniform; **không ép0** | R:NA + PT |
| LN1/LN2 | Gamma ones | Beta zeros | R:DB |
| RPB | `torch.nn.init.trunc_normal_(mean=0,std=0.02,a=-2,b=2)` | Không bias khác | R:NA |

Với initializer trên, weights là (U(-1/\sqrt{f},1/\sqrt{f})), f là fan-in của **tensor weight thực tế**. Conv2d f=(in_channels/groups)×kh×kw; Linear f=in_features; Conv1D gate f=3. Với ConvTranspose groups1, weight layout `[in_channels,out_channels,kh,kw]`, nên fan-in mà initializer sử dụng là **out_channels×kh×kw**, không lấy nhầm in_channels×kh×kw.

Truncation RPB dùng bounds **−2,+2**, không phải ±2std=±0.04. Không reinitialize toàn Linear bằng truncated normal kiểu classifier NAT; DeblurDiNAT không gọi blanket classifier initialization đó. Không zero-init output residual conv hoặc layer cuối của DMFN: đây sẽ là recipe mới.

#### A.7.1. Seed và thứ tự tạo module

- Seed model100; khởi tạo parameters trên CPU FP32 trước khi chuyển GPU.
- Tạo stage1 rồi stage2 bằng RNG stream liên tục; không reset seed giữa hai stage để làm weights ban đầu giống hệt.
- Trong mỗi stage: stem, E1, down1, E2, down2, E3, D3, up2, skip2, D2, up1, skip1, D1, output.
- Trong mỗi ResBlock: conv1 rồi conv2.
- Trong DiNAT: attention QKV → RPB initialization → attention output projection → LN1 → gate Conv1D → LN2 → DMFN input → depthwise → output. Hướng này khớp thứ tự constructor tham khảo, nhưng chưa được DC xác nhận.
- Một block instance có weights riêng; chỉ native/rotated call trong cùng stage dùng lại instances.
- Lưu initial state/hash và module parameter order vào run metadata. Cùng seed nhưng đổi construction order không có nghĩa cùng weights.
