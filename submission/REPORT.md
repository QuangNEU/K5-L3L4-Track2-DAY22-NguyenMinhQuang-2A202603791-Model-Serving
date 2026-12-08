# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Minh Quang · Máy: Windows 11 x64, Intel Core (Gen 11), GPU NVIDIA GeForce RTX 3060 Laptop GPU · Engine + phiên bản: llama.cpp b13070 (llama-server)
Model: Qwen3-1.7B (tier 8gb; đề bài dùng Qwen3-8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` với **Qwen3-1.7B-Q8_0.gguf**, `-np 2`, và bố cục prompt A (đặt khối system + tool cố định ở đầu, giờ và câu hỏi ở cuối). Dưới SLO TTFT p95 ≤ 2 s và ITL ≤ 100 ms, cấu hình `-np 2` đạt knee **4.256** req/s (bằng `-np 1` là 4.256 req/s, cao hơn `-np 4` là 1.703 req/s) với goodput cao nhất đạt **3.091** req/s và ITL p50 chỉ 10–15 ms. Bản `Qwen3-1.7B-Q8_0.gguf` **QUA gate**, trong khi `Qwen3-1.7B-Q4_K_M.gguf` dù decode nhanh hơn (180.2 vs 136.9 tok/s) nhưng **TRƯỢT gate** (top-1 89.8% < 90% và điểm tiếng Việt tụt 6.7 điểm % > 5 điểm) nên không khuyến nghị dùng bản Q4_K_M.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 4.256 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức chuẩn cho attention đầy đủ (GQA): `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element`. Tính trên các config `Qwen3` (`f16`, 2 byte/element):
- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (`28 × 8 × 128`): **114.688 B/token** (`448.0 MiB` ở `-c 4096`).
- `Qwen3-4B.json` và `Qwen3-8B.json` (`36 × 8 × 128`): **147.456 B/token** (`576.0 MiB` ở `-c 4096`).
- `Qwen3-14B.json` (`40 × 8 × 128`): **163.840 B/token** (`640.0 MiB` ở `-c 4096`).

Đối chiếu với `llama-server -v` trên `Qwen3-1.7B-Q4_K_M.gguf` ở `-c 4096`:
- KV `f16`: tính **448.00 MiB**, server cấp phát **448.0 MiB** (lệch **0.00 %**).
- KV `q8_0`: tính **238.00 MiB**, server cấp phát **238.0 MiB** (lệch **0.00 %**).

Hai con số khớp tuyệt đối (≤ 2 %) vì `Qwen3` dùng attention chuẩn (GQA), không có sliding window hay lớp tuyến tính/MLA; với các model hybrid (Qwen3.5/Qwen4) hoặc MLA (DeepSeek), công thức này không áp dụng được nên `servekit/kv.py` từ chối tính thay vì trả số sai.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Bố cục A (đặt khối cố định ở đầu, giờ và câu hỏi ở cuối) sẽ tận dụng được prefix cache ở các lượt sau nên TTFT thấp hơn hẳn; bố cục B (đặt giờ ở đầu) sẽ làm lệch prefix mỗi lượt khiến cache miss toàn bộ, và `--cache-reuse 256` có thể giúp vớt vát lại phần khối cố định phía sau.

Kết quả đo thực tế (20 lượt mỗi biến thể, `-np 1`):
- **A · reuse 0**: TTFT trung vị **21 ms** (`cache_n` trung vị **2990**, chỉ phải tính lại `prompt_n` = **42** token).
- **B · reuse 0**: TTFT trung vị **591 ms** (`cache_n` trung vị **14**, `prompt_n` = **3018**).
- **B · reuse 256**: TTFT trung vị **554 ms** (`cache_n` trung vị **14**, `prompt_n` = **3018**).

**Kết luận:** Dự đoán đúng ở vế đầu (A nhanh hơn B ~28 lần nhờ giữ được 2990 token trong KV cache), nhưng **sai ở vế sau**: `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn kẹt ở 14 token, `prompt_n` vẫn là 3018). Nguyên nhân là cơ chế reuse của `llama.cpp` chỉ bỏ qua token thừa trong cache chứ không bỏ qua token thay đổi ở đầu prompt, nên việc đặt giờ thay đổi ở đầu đã chặn toàn bộ khớp cache phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld ≤ 0.05`, `min_same_top_pct ≥ 90%`, `max_vi_drop_pts ≤ 5` điểm — vì Trợ lý Vận hành gọi tool và xử lý quy định tiếng Việt nên cần giữ phân phối sát bản gốc và độ chính xác không tụt quá 5 điểm phần trăm.

| Bản | GiB | tg128 (tok/s) | pp512 (tok/s) | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M.gguf | 1.03 | 180.2 ± 5.3 | 7391 ± 85 | 0.0232 | 89.8 | 20/30 (66.7%) | **TRƯỢT** |
| Qwen3-1.7B-Q8_0.gguf | 1.71 | 136.9 ± 1.4 | 8087 | 0.0000 | 100.0 | 22/30 (73.3%) | **QUA** |

Đúng như lý thuyết, **quantization tăng tốc pha decode (`tg128`)** từ `136.9` lên `180.2` tok/s (+31.6%) vì decode bị giới hạn bởi băng thông bộ nhớ (memory-bound), nhưng **không tăng tốc pha prefill (`pp512`)** (`7391` so với `8087` tok/s, vì prefill bị giới hạn bởi tính toán compute-bound). Bản `Q4_K_M` trượt cả cửa 1 (`same_top_pct = 89.8% < 90%`) lẫn cửa 3 (giảm 6.7 điểm % so với `Q8_0`), nên chọn `Q8_0`.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson trên `Qwen3-1.7B-Q8_0.gguf` (20 request mỗi mức rate, cùng seed, prefix 2986 token đã warm-up sẵn trên mọi slot, SLO đặt trước: `TTFT p95 ≤ 2 s`, `ITL ≤ 100 ms`):
- **`-np 1`**: knee = **4.256** req/s (p95 TTFT = `1.45 s`, goodput max = `3.069` req/s, ITL p50 = `9 ms`). Từ `5.108` req/s hàng chờ bắt đầu dài ra.
- **`-np 2`**: knee = **4.256** req/s (p95 TTFT = `1.36 s`, goodput max = `3.091` req/s, ITL p50 = `10–15 ms`). Từ `5.108` req/s p95 vượt `2.02 s` và hàng chờ dài ra.
- **`-np 4`**: knee tụt xuống **1.703** req/s (goodput max = `3.287` req/s ở tải cao nhưng hàng chờ phình ra từ mức `2.554` req/s, ITL p50 = `11–16 ms`).

**Đánh đổi khi thêm slot (`-np`):** Trên RTX 3060 Laptop GPU, 1–2 slot đã tận dụng gần hết năng lực xử lý của GPU; tăng lên `-np 4` không giúp tăng knee mà còn làm ITL p50 lúc tải nhẹ tăng từ `9 ms` → `10 ms` → `11 ms` (và lên `14–16 ms` khi có tải đồng thời), đồng thời khiến hàng chờ sớm mất ổn định ở mức rate `2.554` req/s (cộng thêm dao động tự nhiên của mẫu 20 request). Vì vậy `-np 2` (hoặc `-np 1` nếu ưu tiên ITL thấp nhất) là lựa chọn tối ưu.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model:** Báo cáo đo trên `Qwen3-1.7B` (tier `8gb`) thay vì `Qwen3-8B` như đề bài; với 8B thời gian xử lý mỗi request sẽ dài hơn nhiều và knee sẽ thấp hơn.
- **Mốc base KLD:** Do không có file base logits 16-bit (`BF16`) của `Qwen3-1.7B`, bước 3 sử dụng `Qwen3-1.7B-Q8_0.gguf` làm mốc gốc (`--base-model`), nên KLD của `Q8_0` bằng `0` theo định nghĩa.
- **Quy mô tập đo:** Tập văn bản KLD chỉ gồm 8 chunk × 512 token, bộ đánh giá tiếng Việt chỉ có 30 câu (sai số ±1 câu tương đương 3.3 điểm %), và mỗi mức rate ở sweep chỉ đo 20 request (p95 là phần tử thứ 19 nên dễ bị răng cưa).
- **Phạm vi chưa đo:** Chưa thực hiện cửa 2 (needle-in-a-haystack ở context dài 16k/32k) và chưa thử nghiệm KV cache `q8_0` trong sweep.
