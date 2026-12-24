# calcontrol-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của **matched calendar controls cho conformal
prediction theo trạng thái trong chuỗi thời gian tuần hoàn** và câu hỏi:
*gom lỗi conformal theo trạng thái học được có thật sự hơn gom theo cùng số
bin lịch — hay trạng thái chỉ đang mã hoá chu kỳ trong ngày?* Lấy cảm hứng
từ abstract của arXiv:2612.38862 — *Matched Calendar Controls for
State-Conditional Conformal Prediction in Periodic Time Series*
(Emanuele Nardone, nộp 23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống/số liệu của tác giả
> (bin lịch thắng cả 14 thiết lập hồ sơ lỗi ổn định; horizon 336 coverage
> danh nghĩa 0,90 thay đổi Winkler tương đối −1,07% ECL/−23,1% Solar so
> flat, coverage giảm 0,894→0,890 và 0,856→0,838 — là khẳng định của tác
> giả, chưa tái lập; tác giả tự nhận ngưỡng ổn định chọn sau khi xem so
> sánh). Nó tự định nghĩa một mô hình nhỏ mà mọi đại lượng đều tính exact,
> để soi cơ chế khi nào lịch thắng/trạng thái thắng.

## Mô hình

- Một ngày chia `H` pha lịch. Ở pha `h`, lỗi dự báo có phân phối hữu tỉ hữu
  hạn; điểm conformal `X = |lỗi|`. Khoảng đối xứng `[-q, q]` được chấm bằng
  coverage `P(X <= q)` và Winkler ở mức `alpha=1/10`:
  `2q + (2/alpha)·E[(X-q)+]`.
- Một **cách gom** (grouping) chia dữ liệu hiệu chuẩn: flat (một nhóm), bin
  lịch (khối pha liên tục), cụm trạng thái học được (phân hoạch pha tuỳ ý,
  hoặc nhãn lịch bị nhiễu với xác suất `eps`), hay gom theo regime thật.
  Mỗi nhóm lấy quantile conformal riêng từ mẫu hiệu chuẩn của nó:
  phần tử thứ `ceil((n+1)(1-alpha))` nhỏ nhất, chặn ở max.
- Đánh giá test exact theo phân phối test hữu tỉ đã biết; kỳ vọng theo ngẫu
  nhiên hiệu chuẩn cũng exact qua phân phối thứ tự thống kê
  `P(q <= x) = P(Bin(n, F(x)) >= k)`. So sánh các cách gom **cùng số nhóm**
  (matched) vì thế không có nhiễu Monte Carlo.
- Thêm: hồ sơ thang lỗi trôi (drift) giữa hiệu chuẩn và test, regime ẩn
  trong pha, lệch pha phát hành/pha đích, vị trí biên bin, và chọn ngưỡng
  ổn định hậu nghiệm (post-hoc).

## Phát hiện chính (benchmark 8 bảng, `benchmarks/bench.py`)

1. **Lịch là phân hoạch trung vị, không phải phân hoạch tối ưu.** Census 60
   hồ sơ thang ngẫu nhiên `H=6, K=3` (90 phân hoạch): bin lịch thắng flat
   59/60, thắng phân hoạch trạng thái trung vị 28/60, thắng phân hoạch tốt
   nhất chỉ 2/60; Winkler trung bình flat 5,9456 / lịch 5,3310 / tốt nhất
   4,5226, hạng trung bình của lịch 44,6/90. Trạng thái học được chỉ cần hơn
   trung vị là đã hơn lịch — nhưng phải học được thật, xem mục 5.
2. **Flat giữ coverage tổng, bỏ rơi pha khó.** Thang `r^h`: coverage tổng
   của flat ~0,91 mọi `r` nhưng pha khó nhất chỉ 0,632–0,737; gom theo pha
   đưa mọi pha về ~0,932 và cắt Winkler 44% ở `r=2` (13,235→7,399), 60% ở
   `r=4`. Mã hoá pha một mình đã mua phần lớn lợi ích.
3. **Chia nhóm nhỏ quá thì quantile conformal sụp coverage.** `n=3`/pha:
   gom từng pha coverage 0,779 (chỉ số thứ tự bị chặn ở max mẫu), `n=5`:
   0,861; từ `n=10` mới hồi ~0,936. Bin đôi (gộp 2 pha) bền hơn ở `n` nhỏ
   và thắng Winkler cả khi `n` lớn nếu hai pha kề nhau giống nhau.
4. **Lịch chỉ thắng khi hồ sơ ổn định; trôi là sụp, flat thì không.** Hồ sơ
   (1,2,4,8) trôi về đảo ngược theo `lambda`: lịch thắng tới `lambda=1/4`,
   flat thắng từ `3/8`; coverage gom-theo-pha rơi 0,932→0,652 ở `lambda=1`
   trong khi flat giữ ~0,91–0,99 mọi `lambda`. Winkler thấp hơn có thể đi
   kèm coverage thấp hơn hẳn (lambda=1/8: Winkler tốt nhất 8,53 nhưng
   coverage 0,816) — đúng dạng đánh đổi tác giả báo trên Solar.
5. **Nhãn trạng thái nhiễu một chút là thua lịch.** Trạng thái = nhãn bin
   lịch lật với xác suất `eps`: `eps=1/20` Winkler đã 5,463 so lịch 4,903
   (+11%); `eps=1/2` thoái hoá về gần flat (7,382). Trạng thái học được phải
   rất sạch mới đáng dùng thay lịch.
6. **Trạng thái thắng khi có regime thật ngoài lịch — và ngưỡng rõ.**
   Regime trong pha nhân/chia thang theo `m`: `m<=1,25` lịch thắng
   (3,505 so 3,834), `m>=1,5` trạng thái-theo-regime thắng (4,052 so
   4,208), chênh lớn dần theo `m`; gom cả hai chiều (4 nhóm) luôn tốt nhất.
   Câu hỏi đúng không phải "lịch hay trạng thái" mà "regime mạnh hơn chu kỳ
   bao nhiêu".
7. **Lệch pha và biên bin giết lợi ích lịch.** Gom theo pha phát hành trong
   khi lỗi thuộc pha đích lệch 1: coverage 0,932→0,609, Winkler 7,40→17,57
   (tệ hơn flat 13,23). Bin lịch đặt biên sai chỗ (thang 1,4,4,1): Winkler
   7,480 tệ hơn cả flat 7,435, trong khi bin dịch nửa chu kỳ đạt 4,903 —
   vị trí biên quan trọng ngang số bin.
8. **Chọn ngưỡng ổn định hậu nghiệm thổi phồng tỉ lệ thắng.** 80 thiết lập
   trôi khác nhau: lịch thắng tổng thể 50/80 (62,5%); ngưỡng ổn định đăng ký
   trước `>=3/4` giữ 35 thiết lập, thắng 32/35 (91,4%); chọn ngưỡng tốt
   nhất sau khi xem kết quả cho 9/9 (100%). "Thắng mọi thiết lập ổn định"
   phụ thuộc mạnh vào việc ngưỡng được chốt khi nào.

## Chạy

```bash
python3 -m unittest discover -s tests   # 29 test
python3 -m benchmarks.bench             # 8 bảng, ~8 giây
```

## English summary

Exact rational toy model of matched calendar controls for
state-conditional conformal prediction in periodic time series
(inspired by the abstract of arXiv:2612.38862; author's system and
numbers not reproduced). Findings: calendar bins are the median
matched-count partition (beat flat 59/60 profiles, best partition
only 2/60); flat calibration keeps overall coverage while abandoning
the hardest phase (0.63); tiny calibration groups collapse conformal
coverage (0.779 at n=3/phase); calendar grouping wins only under a
stable daily error profile and collapses under drift while flat does
not; 5% state-label noise already loses to calendar bins; a true
within-phase regime beats calendar past a clear strength threshold;
issue/target phase shift and bin-boundary placement can erase the
calendar advantage; post-hoc stability thresholds inflate win rates
(62.5% overall → 91.4% pre-registered → 100% post-hoc).

MIT License.
