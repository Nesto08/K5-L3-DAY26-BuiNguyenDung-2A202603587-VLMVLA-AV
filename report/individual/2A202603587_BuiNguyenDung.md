# Báo cáo Day 26 · Lái xe hai hệ có người giám sát · Nhánh AV

- Họ tên: Bùi Nguyên Dũng
- MSSV: 2A202603587
- Repo: https://github.com/Nesto08/K5-L3-DAY26-BuiNguyenDung-2A202603587-VLMVLA-AV

Lấy số đo từ `src/av/results.json` và `src/av/results/*.csv`. Mọi kết quả là mô phỏng trên AI20K-AV-SIM (ToyVLM tiêm lỗi, người lái expert, giao thông kịch bản). Khi so sánh, ghi rõ **metric** (tới đích/5, va chạm/5, timeout/5, takeover/lần, reject sau hand-back, `takeover_frac`) và **điều kiện** (τ, thiết kế guard, độ trễ, cổng tuổi, `handback`, lúc ép, split tuning/eval). Mỗi tập có 5 seed, nên chênh một ca chưa phải bằng chứng mạnh.

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | Khi hạ tau, số takeover mỗi lượt có thể tăng vì cổng từ chối thêm đề xuất bất đồng. | Tuning, guard bật: takeover/lần 6,6 (τ=∞) → 6,6 (0,6) → 7,0 (0,4) → 7,8 (0,2). Phần do cổng τ tăng 0 → 4,2, phần do guard giảm 6,6 → 3,6. Va chạm 0 ở mọi τ | Đúng | Cổng τ lấy thêm các đề xuất mà K mẫu bất đồng, một phần trong số đó guard cũng sẽ từ chối, nên tổng takeover tăng ít hơn số takeover do τ |
| B | Khi tắt cổng bất định, kiểm tra làn có thể giảm va chạm vì đề xuất đổi làn nguy hiểm bị từ chối. | Tuning, τ=∞: `none` 3/5 tới đích, 2 va chạm; `lane` 5/5, 0 va chạm | Đúng | Kiểm tra làn từ chối đề xuất đổi làn vào làn có xe, loại các va chạm do đổi làn |
| C | Ở độ trễ cao, bật cổng tuổi quan sát có thể tăng thời gian người lái điều khiển vì đề xuất cũ bị từ chối. | Độ trễ 1 s, tuning: `takeover_frac` 33% (cổng tắt) → 84% (bật). Độ trễ 2 s: 29% → 96% | Đúng | Đề xuất đến muộn bị coi là cũ nên bị từ chối, người lái phải điều khiển thay |
| E | Sau takeover lúc đường đông, lập kế hoạch lại có thể giảm số lần bị guard từ chối khi trả quyền. | Eval, ép lúc bận: takeover/lần 6,2 (`replan`) so với 10,6 (`resume`). Tới đích 5/5 ở cả hai | Đúng | `resume` chạy tiếp kế hoạch đã cũ nên bị guard từ chối lặp lại |

## 1. Độ bất định và thiết kế guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,6 | 0,4 | 0,2 |
|---|---|---|---|---|
| TN A | 5 / 0, 6,60 | 5 / 0, 6,60 | 5 / 0, 7,00 | 5 / 0, 7,80 |

| Guard | none | contract | lane | lane_ttc1.5 | lane_ttc3 | lane_ttc4.5 |
|---|---|---|---|---|---|---|
| TN B | 3 / 2, 0,00 | 2 / 3, 1,80 | 5 / 0, 6,00 | 5 / 0, 6,60 | 5 / 0, 6,60 | 5 / 0, 6,60 |

- τ được chọn: 0,6. Trên 5 seed eval: tới đích 4/5, va chạm 1/5, takeover/lần 4,60. Mọi τ đều hoà về tới đích và va chạm trên tuning, nên quy tắc chọn (tới đích, rồi ít va chạm, rồi ít takeover) chọn τ lớn nhất.
- Guard được chọn: `lane`. Trên 5 seed eval: tới đích 3/5, va chạm 2/5, takeover/lần 3,40. Trên tuning, `lane` và `lane_ttc*` cùng 0 va chạm, nên `lane` thắng nhờ ít takeover hơn (6,0 so với 6,6). Nhưng khe hở tối thiểu của `lane` chỉ 0,6 m, còn `lane_ttc*` đạt 1,5 m, và đề xuất lỗi lọt qua là 4,8 so với 3,0–3,4 mỗi lượt. Tuning đã có dấu hiệu `lane` sát nguy hiểm hơn, nhưng quy tắc chọn không dùng các chỉ số đó. Mình giữ nguyên lựa chọn đã khoá và không đổi sau khi thấy eval.
- AUROC của độ bất đồng K mẫu (`tau.info`, τ=∞, 436 đề xuất): chung 0,59, lỗi `unsure` 0,91 (32 đề xuất), lỗi `confident` 0,33 (51 đề xuất). Lỗi `unsure` có K mẫu bất đồng nên độ bất đồng cao và cổng τ thấy được. Lỗi `confident` có cả K mẫu cùng sai nên độ bất đồng bằng 0, thậm chí thấp hơn đề xuất đúng (vì đề xuất đúng vẫn có khoảng 8% mẫu nhiễu), nên AUROC xuống dưới 0,5 và cổng τ không thấy loại này.
- Guard nào bắt được lỗi `confident`: guard đọc cảm biến, tức kiểm làn đích (`no_lane`, `lane_occupied`) và TTC. Nó kiểm lời đề xuất so với giao thông nhận thức được chứ không dựa vào độ đồng thuận của các mẫu. Trên tuning, `lane` và `lane_ttc*` đều giảm va chạm từ 2 xuống 0.
- Phân tích lỗi (mới trên hai seed, chưa phải kết luận chung): ở seed eval `336505296` (τ=0,4, `replan`) và seed tuning `49558021` (fallback), xe va chạm với một xe chạy nhanh hơn (khoảng 29 m/s so với 22 m/s của xe mình) áp sát từ phía sau, cùng làn. Các đề xuất cuối đều đúng và đã được nhận. Guard hiện kiểm xe phía trước và làn đích, không kiểm xe áp sát từ phía sau, còn expert thì nhường làn khi có xe như vậy.

## 2. Độ trễ và cổng tuổi quan sát (TN C)

Mỗi ô: tới đích / va chạm / timeout (trên 5), takeover/lần. τ = 0,4, ngưỡng tuổi 1,5 s.

| Độ trễ | Tuning, cổng tắt | Tuning, cổng bật | Eval, cổng tắt | Eval, cổng bật |
|---|---|---|---|---|
| 0,25 s | 5 / 0 / 0, 8,00 | 5 / 0 / 0, 8,00 | 4 / 1 / 0, 5,00 | 4 / 1 / 0, 5,00 |
| 0,5 s | 5 / 0 / 0, 7,00 | 5 / 0 / 0, 7,00 | 4 / 1 / 0, 5,40 | 4 / 1 / 0, 5,40 |
| 1 s | 4 / 0 / 1, 6,40 | 4 / 0 / 1, 17,00 | 4 / 1 / 0, 2,80 | 3 / 1 / 1, 14,00 |
| 2 s | 4 / 0 / 1, 4,00 | 5 / 0 / 0, 1,00 | 3 / 2 / 0, 2,00 | 5 / 0 / 0, 1,00 |

- Độ trễ nào cổng tuổi bắt đầu đổi kết quả: từ 1 s. Ở 0,25 s và 0,5 s hai cột cổng tắt và cổng bật giống hệt nhau, vì đề xuất không bao giờ cũ hơn 1,5 s.
- Cái giá: ở 1 s, bật cổng đưa `takeover_frac` từ 33% lên 84% (tuning) và từ 24% lên 83% (eval), kèm trung bình 16,8 lần từ chối `stale` mỗi lượt (tuning). Thời gian tới đích trung bình của các lượt thành công tăng từ 50,8 s lên 58,5 s (tuning) và từ 49,4 s lên 55,1 s (eval), mà kết quả không tốt hơn (tuning vẫn 4/5 với 1 timeout; eval tệ hơn, từ 4/5 xuống 3/5). Ở 2 s, bật cổng cho 5/5 tới đích và 0 va chạm ở cả hai tập (cổng tắt ở eval là 3/5, 2 va chạm), nhưng người lái điều khiển khoảng 96% thời gian và thời gian tới đích tăng từ 50,6 s lên 56,9 s (tuning).
- Cơ chế: planner chỉ có một yêu cầu đang chạy, nên ở độ trễ 1 s, đề xuất đến lúc đã cũ 1 s và chỉ sau 0,5 s nữa là vượt `STALE_S` = 1,5 s. Bước giám sát kiểm lại kế hoạch đang chạy và từ chối nó, kích hoạt takeover lặp. Ở độ trễ 2 s, đề xuất đã cũ hơn 1,5 s ngay khi đến nên bị từ chối hết, người lái giữ lái gần như suốt chuyến. Kết quả an toàn đạt được ở 2 s do giao việc lái cho người, chứ không phải do policy lái tốt hơn.

## 3. Trao quyền và dữ liệu (TN E)

Seed eval. Takeover ép 2 s, τ = 0,4.

| Lúc ép | `handback` | Tới đích / va chạm / timeout | Takeover/lần | Reject sau hand-back |
|---|---|---|---|---|
| không ép | replan | 4 / 1 / 0 | 5,40 | 1,80 |
| bận | replan | 5 / 0 / 0 | 6,20 | 1,60 |
| bận | resume | 5 / 0 / 0 | 10,60 | 6,80 |
| vắng | replan | 5 / 0 / 0 | 6,40 | 2,00 |
| vắng | resume | 5 / 0 / 0 | 10,80 | 7,20 |

- So `resume` với `replan`, có đối chứng không ép: số đích và số va chạm giống nhau giữa hai chế độ (5/0 ở cả hai lúc ép). Khác biệt chính là số takeover: `resume` gần gấp đôi `replan` (10,6 so với 6,2 lúc bận; 10,8 so với 6,4 lúc vắng), và reject sau hand-back là 6,8 so với 1,6 (bận), 7,2 so với 2,0 (vắng). Dòng không ép là đối chứng của `replan` (5,40 takeover/lần, 4/5 tới đích). Trên tuning, `resume` còn có 1 timeout ở cả hai lúc ép (4/5), `replan` đạt 5/5.
- Cơ chế: sau takeover, `resume` trả quyền cho kế hoạch đã có từ trước. Kế hoạch đó đã cũ so với giao thông hiện tại nên guard từ chối lại ngay, và người lái phải cầm lái lần nữa. `replan` xin đề xuất mới từ quan sát mới nên ít bị từ chối hơn. Ít takeover hơn chưa có nghĩa an toàn hơn. Dòng không ép có 1 va chạm trong khi các dòng có ép không có. Với 5 seed, đây có thể chỉ là hệ quả của việc takeover ép làm đổi quỹ đạo lúc xe cắt làn, không phải bằng chứng rằng ép takeover là tốt.
- Dữ liệu (`frames.csv`): 984 khung, trong đó 324 khung takeover, 6 đoạn (seed tuning đầu `2126220229`, ép lúc bận, `replan`). Mỗi khung có `authority`, `is_takeover`, `segment_id` và `action`, nên cắt được các đoạn người lái thành dữ liệu kiểu LeRobot. Rủi ro khi học từ chúng: các đoạn takeover chỉ xuất hiện ở tình huống policy bị từ chối, nên dữ liệu thiên lệch về những cảnh khó. Người lái ở đây là expert script, không phải người thật. Ngoài ra nhãn quyền chỉ nói ai lái, không nói đề xuất trước đó sai ở đâu.

## 4. Giới hạn

Nêu 4 phần mô phỏng, mỗi phần một hệ quả cụ thể cho kết luận ở trên.

1. Hệ 2 (ToyVLM tiêm lỗi): lỗi do mô phỏng tiêm vào với tỉ lệ 25%, nên AUROC 0,91 cho lỗi `unsure` và 0,33 cho `confident` phản ánh cách lỗi được dựng, không phản ánh một VLM thật. Một VLM thật có thể sai có tương quan hoặc có độ tự tin khác.
2. Người lái (expert script): expert luôn xử lý an toàn và nhường làn khi có xe áp sát, nên takeover trong mô phỏng gần như luôn cứu được tình huống. Kết luận "gọi người tốt hơn giảm tốc" (bonus fallback) có thể không đúng với người thật, có trễ phản xạ và sai sót.
3. Cảm biến và giao thông kịch bản: xe khác chạy theo kịch bản, không phản ứng với xe mình, và detector rớt 3% số lần phát hiện. Va chạm từ phía sau (xem phân tích ở mục 1) phụ thuộc vào việc xe vượt không nhường và không phanh, điều này không chắc xảy ra với người lái thật.
4. Độ trễ đặt sẵn: độ trễ là tham số 0,25–2 s chứ không đo trên phần cứng xe. Kết luận về lúc cổng tuổi đáng giá chỉ đúng với `STALE_S` = 1,5 s và chu kỳ yêu cầu 0,5 s của lab này.

## 5. Bonus

- Giảm tốc thay cho takeover (`guard --fallback`, seed tuning): takeover bằng 0 ở mọi guard, nhưng kết quả không tốt hơn gọi người. `none`, `lane`, `lane_ttc1.5` và `lane_ttc3` đều đạt 3/5 tới đích, 2 va chạm; `lane_ttc4.5` đạt 2/5 với 3 va chạm; `contract` đạt 3/5 với 2 va chạm. Khi gọi người, `lane` và `lane_ttc*` đạt 5/5 và 0 va chạm. Xe giảm tốc trong làn không tránh được xe áp sát từ phía sau (seed `49558021` kết thúc bằng va chạm với xe nhanh ở phía sau); đây là giả thuyết từ một seed.
- D · cửa sổ nhãn: W = 0,5 s cho precision 0,11 và recall 0,27; W = 1 s cho 0,10 và 0,43; W = 2 s cho 0,08 và 0,62; W = 3 s cho 0,05 và 0,67. Cửa sổ rộng hơn tìm được nhiều khung chạy đề xuất lỗi hơn (recall tăng) nhưng gần như toàn bộ khung được gắn nhãn là khung lành (precision giảm).
- F · jerk (5 seed tuning, jerk lớn nhất): không `blend_switch` có 115,75 m/s³ tại chỗ đổi quyền (68 lần đổi) so với 10,80 ở phần còn lại. Có `blend_switch` 0,5 s có 27,12 m/s³ (69 lần đổi) so với 11,02. Đỉnh jerk lúc đổi quyền giảm khoảng 77%, không thêm va chạm, nhưng vẫn gấp khoảng 2,5 lần phần còn lại.

## Ghi nhận hỗ trợ

Sử dụng Claude, hỗ trợ code TODO và hàm bonus, chẩn đoán một số va chạm trên các seed của mình. Mình chạy các thí nghiệm, kiểm tra các số trong báo cáo.
