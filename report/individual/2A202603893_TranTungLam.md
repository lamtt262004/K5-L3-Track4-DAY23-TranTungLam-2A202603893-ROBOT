# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Trần Tùng Lâm
- MSSV: 2A202603893
- Nhánh chính: ROBOT
- Dùng AI thế nào (nếu có): Dùng Claude Code viết một số TODO trong `robot_lab/solution.py`, hỗ trợ viết kết luận.

Quy ước: "trung bình 4 seed" = trung bình trên 4 seed của split đó. Seed tuning `[286510, 841165, 634395, 251269]`, seed eval `[110285, 928204, 420289, 865693]`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `27 passed in 5.42s` (8 TODO + bonus `reid_lookup`).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 4 (`associate`, Hungarian). Điểm dễ sai là lọc gate **sau** khi giải: với `[[.49, .51], [0, .49]]`, `max_cost = .5`, Hungarian không gate sẽ chọn (0,1)+(1,0) (tổng 0.51) rồi bỏ cặp 0.51, còn 1 cặp. Phải thay ô `> max_cost` bằng `INF_COST` **trước** `linear_sum_assignment` thì mới ra 2 cặp (0,0),(1,1). Lỗi đầu tiên tôi gặp thực ra là ở môi trường: pytest 9.2.0 báo `AttributeError: 'NodeId' object has no attribute '_str_cache'`, và console cp1252 không in được tiếng Việt (sửa bằng `PYTHONUTF8=1`). Lần `check` lỗi đó vẫn còn trong `runs.csv`.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):

> Tôi đoán HOTA (tuning, normal, trung bình 4 seed) cao nhất ở q lớn (1.2 hoặc 2.4) với r 0.03, vì ở A chưa bật CMC: khi robot quay 0.5 rad/s cả ảnh trượt ~30 px/khung, đó là gia tốc không có trong mô hình CV nên cần Q lớn để KF bám kịp và box dự đoán còn chồng IoU >= 0.2. Detector có nhiễu tâm ~0.015h+1 px và chiều cao ~0.03h, nên r 0.06 khai báo R quá lớn -> NIS_mean < 4, r 0.015 -> NIS > 4. Hai ô cùng tỉ lệ q/r (vd q0.6 r0.03 và q1.2 r0.06) cho gain Kalman gần như nhau nên HOTA gần bằng nhau, nhưng NIS khác khoảng 4 lần vì S tỉ lệ với r^2. Chênh HOTA giữa các ô có lẽ nhỏ (< 0.03).

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | q 0.6 · r 0.06 | 0.2827 | 0.3084 | 2.1913 |
| chọn | q 2.4 · r 0.03 | 0.3075 | 0.3405 | 2.9707 |

(normal, trung bình 4 seed. Cấu hình chọn có NIS_mean tuning 3.8093, IDSW eval 129.75 so với 182.75 của mặc định, FP eval 5.25 so với 74.75.)

- **NIS so với 4.** Cấu hình chọn có NIS_mean 3.81 trên tuning nhưng 2.97 trên eval (normal), tức thấp hơn 4 khoảng 1.0. Bộ lọc **hơi thiếu tự tin**: S khai báo lớn hơn sai lệch thực tế. Q lớn (q 2.4) được chọn để "gánh" các cú quay của robot, nên ở những đoạn robot đi thẳng P dự đoán bị thổi phồng. Gate và ghép cặp cũng kéo NIS xuống: chỉ cặp có IoU ≥ 0.2 mới được update, nên các innovation lớn nhất (đúng những lúc bộ lọc sai nhiều) bị cắt khỏi thống kê. Đây là phân phối χ² bị cụt đuôi phải, nên trung bình đo được thấp hơn giá trị thật. Ngược lại, một lần ghép nhầm sẽ đẩy NIS lên. Ở B, khi bật CMC, NIS_mean giảm tiếp còn 2.39 (eval, normal, `+ bù chuyển động camera`), vì phần chuyển động do quay đã được CMC bù mà q vẫn để 2.4.
- **Hai ô cùng tỉ lệ q / r.**
  - Tỉ lệ 20: q 0.3·r 0.015 / q 0.6·r 0.03 / q 1.2·r 0.06 cho HOTA tuning 0.2992 / 0.2998 / 0.3002 (gần như bằng nhau), nhưng NIS_mean 29.08 / 7.40 / 1.95.
  - Tỉ lệ 40: q 0.6·r 0.015 / q 1.2·r 0.03 / q 2.4·r 0.06 cho HOTA 0.3047 / 0.3050 / 0.3052, nhưng NIS 19.77 / 5.12 / 1.40. FP cũng gần như trùng nhau (25.25 / 25.25 / 26.5).
  - Giải thích: nhân cả Q và R với cùng hệ số c² thì P (sau vài bước), S và gain K = P Hᵀ S⁻¹ đều giữ nguyên tỉ lệ, nên K không đổi. Quỹ đạo ước lượng, box dự đoán và việc ghép cặp vì vậy gần như giống hệt, và HOTA không đổi. Ngược lại, NIS = yᵀ S⁻¹ y với y (sai lệch thật) không đổi còn S nhân c², nên mỗi lần r nhân đôi thì NIS chia khoảng 4 (29.08/7.40 = 3.93, 7.40/1.95 = 3.79). HOTA chỉ đo **hình dạng** của bộ lọc (tỉ lệ Q/R), còn NIS đo **thang tuyệt đối** của độ bất định khai báo. Khác biệt nhỏ còn lại đến từ P khởi tạo (phần vận tốc `1.0·h` không tỉ lệ với r) và sàn `max(h, 8)` của R.
- **Dự đoán đúng hay sai.**
  - Đúng: HOTA cao nhất ở q lớn với r 0.03 (q 2.4·r 0.03, 0.3075 tuning). NIS ở r 0.06 < 4 và ở r 0.015 > 4. Cùng tỉ lệ q/r thì HOTA gần như không đổi còn NIS đổi khoảng 4 lần. Chênh HOTA giữa các ô < 0.03 trên phần lớn lưới.
  - Sai một phần: khoảng cách giữa ô tốt nhất và ô kém nhất là 0.3075 − 0.2646 = 0.043 (tuning), lớn hơn 0.03 tôi đoán. Ô q 0.3·r 0.06 kém hẳn (IDSW 230.25, FP 143.75), vì Q quá nhỏ so với R khiến KF gần như không bám được khi robot quay.
  - Ngoài ra, ô HOTA tốt nhất (0.3075) chỉ hơn q 1.2·r 0.015 (0.3071) 0.0004, tức HOTA gần như phẳng theo hướng tỉ lệ q/r ≥ 40. Ô được chọn tình cờ cũng có NIS gần 4 nhất, nên ở đây HOTA và NIS chọn gần như cùng một ô.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):

> Tôi đoán bậc tăng HOTA nhiều nhất (eval, normal, trung bình 4 seed) là '+ bù chuyển động camera', vì khi robot quay ~0.5 rad/s ảnh trượt ~30 px/khung: box dự đoán lệch khỏi người, IoU < 0.2 nên track bị mất rồi mở ID mới; CMC dời tâm box theo homography yaw nên giữ được ghép cặp (IDSW giảm, AssA tăng). Hungarian so với greedy chênh rất nhỏ (|dHOTA| < 0.005) vì sau gate IoU >= 0.2 mỗi track thường chỉ còn 1 ứng viên, hiếm khi có xung đột. ByteTrack tăng vừa phải nhờ cứu track bị che (detection điểm 0.2-0.5). Ngoại hình giúp ít ở normal nhưng nhiều hơn ở dense, nơi người cắt nhau nhiều hơn; ở dense ByteTrack và ngoại hình quan trọng hơn nhưng CMC vẫn lớn nhất.

Eval, trung bình 4 seed, q 2.4 · r 0.03 (chọn ở A):

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.3244 | 0.3781 | 132.5 | 0.2822 |
| IoU · Hungarian · 1 tầng | 0.3237 | 0.3764 | 133.75 | 0.2832 |
| + ByteTrack 2 tầng | 0.3405 | 0.3884 | 129.75 | 0.2961 |
| + ngoại hình (ReID) | 0.3500 | 0.4036 | 122.5 | 0.3038 |
| + bù chuyển động camera | 0.4047 | 0.4418 | 91.0 | 0.3553 |
| + ReID + CMC | 0.4200 | 0.4627 | 79.5 | 0.3609 |

(IDF1 và IDSW: eval, normal. Bậc "+ bù chuyển động camera" là ByteTrack + CMC, không có ngoại hình. "+ ReID + CMC" có cả hai.)

- **Bậc tăng HOTA nhiều nhất và cơ chế.** `+ bù chuyển động camera`: +0.0547 HOTA so với bậc ngay trước (0.3500 → 0.4047, eval, normal), +0.0515 ở dense (0.3038 → 0.3553). Robot quay khoảng 0.5 rad/s, tức khoảng 0.05 rad mỗi khung. Với f = 600 px, ảnh trượt f·tan(0.05) ≈ 30 px/khung, so với một người ở xa chỉ rộng khoảng 20–40 px. Mô hình CV không biết điều này, nên box dự đoán trượt khỏi người, IoU < 0.2 và gate loại cặp đúng. CMC dời tâm box theo homography từ yaw odometry trước khi tính IoU, nên cặp đúng lại qua được gate. Lợi ích nằm ở cả hai phía của HOTA:
  - AssA 0.2454 → 0.2808 và IDSW 122.5 → 91.0: giữ được ID qua cú quay.
  - DetA 0.5025 → 0.5867, FN 2127.75 → 1641.5: track không bị mất nên vẫn được xuất. Khi mất track, ID mới cần `n_init = 3` khung mới được xuất, nên mỗi lần mất là vài khung FN.

  Phần DetA tăng mạnh như vậy tôi không dự đoán trước.
- **Hungarian so với greedy.** Hungarian kém greedy 0.0007 HOTA (0.3237 so với 0.3244, eval, normal), hơn 0.0010 ở dense (0.2832 so với 0.2822). Trên tuning normal, greedy còn hơn 0.0036 (0.2966 so với 0.2930). Chênh nhỏ vì sau gate IoU ≥ 0.2 (cost ≤ 0.8), hầu hết hàng của ma trận cost chỉ còn 1 ứng viên hợp lệ: người ở các độ sâu khác nhau ít khi chồng box đủ nhiều. Tôi đo bằng một script phân tích (chỉ đọc, bậc `IoU · Hungarian · 1 tầng`, 4 seed tuning). Trong các hàng có ít nhất một ứng viên, 98.3 % (normal) và 97.7 % (dense) có **đúng 1** ứng viên. 88.7 % (normal) và 83.6 % (dense) số detection có ứng viên chỉ chồng với đúng 1 track. Khi mỗi hàng và mỗi cột chỉ có một ô hữu hạn, greedy và Hungarian ra cùng một lời giải. Phản ví dụ kiểu `[[1, 2], [2, 100]]` cần hai track cùng tranh hai detection với cost xấp xỉ nhau, mà chuyện này chỉ xảy ra lúc hai người cắt nhau (nhóm `swap_0gap`, 39/431 lần đổi ID ở mục 5). Tối ưu tổng cost cũng không đồng nghĩa với ghép đúng người: lúc đó IoU không phân biệt được hai box chồng nhau, nên Hungarian có thể chọn sai không kém greedy. Kết luận: |ΔHOTA| ≤ 0.004 trên mọi split và mật độ, khớp dự đoán.
- **`dense` có đổi kết luận không.** Không đổi thứ hạng: CMC vẫn là bậc lớn nhất (+0.0515 dense so với +0.0547 normal), Hungarian ≈ greedy. Khác về chi tiết:
  - ByteTrack tăng HOTA ít hơn một chút ở dense (+0.0129 so với +0.0168) nhưng đổi lại nhiều FP hơn (4.25 → 16.0 so với 2.75 → 5.25): cảnh đông có nhiều detection điểm thấp dễ ghép nhầm hơn.
  - Ngoại hình giảm IDSW nhiều hơn ở dense về số tuyệt đối (233.0 → 212.0, so với 129.75 → 122.5 ở normal), nhưng HOTA eval chỉ tăng +0.0077 ở dense, so với +0.0095 ở normal. Như vậy dự đoán "ngoại hình giúp nhiều hơn ở dense" đúng nếu đo bằng IDSW (eval) và HOTA (tuning: +0.0051 dense so với +0.0013 normal), nhưng sai nếu đo bằng HOTA eval.
  - Ngoại hình đặt trên CMC (`+ ReID + CMC` so với `+ bù chuyển động camera`) tăng +0.0153 ở normal nhưng chỉ +0.0056 ở dense.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):

> Tôi đoán HOTA (tuning, normal, trung bình 4 seed) cao nhất ở n_init 1 hoặc 3 với max_age 60. Lý do: new_thresh 0.7 đã chặn phần lớn FP (FP ngẫu nhiên điểm 0.1-0.5, ma-nơ-canh ~0.48) nên n_init nhỏ ít làm tăng FP mà lại xuất track sớm hơn (DetA tăng); n_init 5 làm track tentative dễ chết vì một lần trượt khi bị che, mất recall. max_age dài (60 khung = 6 s) giữ track qua quãng bị che hoặc ra khỏi khung khi robot quay rồi quay lại, nên IDSW giảm và AssA tăng; max_age 5 làm vỡ track thành nhiều ID (IDSW tăng mạnh). Đánh đổi: n_init 1 tăng FP một chút, max_age 60 có thể ghép nhầm sau quãng coast dài trong cảnh đông.

- **Cấu hình chọn, FP và IDSW so với mặc định (eval).** Chọn `n_init 1 · max_age 30` (HOTA tuning 0.3925, so với 0.3753 của mặc định `n_init 3 · max_age 30`). Trên eval, normal, trung bình 4 seed:
  - HOTA 0.4200 → 0.4334, DetA 0.5876 → 0.6232, AssA 0.3015 → 0.3026, MOTA 0.6610 → 0.7019.
  - FP 8.75 → 9.25, FN 1640.5 → 1426.5.
  - IDSW 79.5 → 87.5 (tăng), IDF1 0.4627 → 0.4623 (gần như không đổi).
- **Đánh đổi.**
  - **n_init nhỏ thì** track được xuất ngay từ khung đầu: DetA tăng, FN giảm khoảng 214. Nhưng mỗi lần một người bị mất rồi được phát hiện lại, track mới cũng được xuất ngay, nên lần mất đó bị tính là một IDSW. Với n_init 3, track mới chưa kịp confirmed và những khung đó chỉ tính là FN. FP chỉ tăng nhẹ ở eval (+0.5) vì `new_thresh 0.7` đã chặn FP ngẫu nhiên (điểm 0.1–0.5) và ma-nơ-canh (khoảng 0.48). Trên tuning FP tăng rõ hơn (3.75 → 13.75), nhưng vẫn rất nhỏ so với khoảng 1500 FN. n_init 5 kém nhất (HOTA tuning 0.3584 ở max_age 30) vì mất recall (FN 1968.75), dù IDSW thấp nhất (83.75).
  - **max_age ngắn (5 khung) thì** track vỡ thành nhiều ID: AssA tuning 0.2166 so với 0.2566 (n_init 1). **max_age dài (60) không giúp thêm**: HOTA tuning 0.3911 so với 0.3925 ở max_age 30, IDSW 104.0 so với 101.5. Phần này tôi đoán sai. Track sống thêm 3 s nhưng chỉ coast bằng mô hình CV với q 2.4, nên P và box dự đoán trôi xa và lớn dần. Khi người quay lại, IoU với box đã trôi thường < 0.2, nên việc giữ track lâu hơn không cứu được ID: cần một tín hiệu không phụ thuộc vị trí, tức re-ID bằng ngoại hình (xem D).

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (cấu hình C `n_init 1 · max_age 30`, 4 seed tuning, normal, từ `results/diagnose_tuning.csv`):

| seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike |
|---|---:|---:|---:|---:|---:|---:|
| 286510 | 109 | 10 | 49 | 50 | 74 | 18 |
| 841165 | 97 | 6 | 59 | 32 | 60 | 15 |
| 634395 | 97 | 13 | 42 | 42 | 56 | 16 |
| 251269 | 128 | 10 | 72 | 46 | 84 | 6 |
| **tổng** | **431** | **39** | **222** | **170** | **274** | **55** |

- **Loại đổi ID nhiều nhất.** `gap_2_29` (222/431 = 52 %, bị che ngắn 0.2–2.9 s), tiếp theo là `reentry_30plus` (170/431 = 39 %). Cờ ngữ cảnh đi kèm nhiều nhất là `while_turning` (274/431 = 64 %). Dù đã có CMC, cú quay vẫn đẩy người ra khỏi khung (gây reentry) hoặc làm box trôi, vì CMC chỉ dời tâm, còn vận tốc và P không được biến đổi theo. `swap_0gap` (hai người cắt nhau) chỉ có 39: IoU cộng ngoại hình xử lý phần lớn các lần cắt nhau. `lookalike` có 55, đáng kể so với việc chỉ 4 trong khoảng 30 người có cặp mặc giống nhau.
- **Một ví dụ cụ thể.** Dòng `286510,5.4,4,13,16,4,False,False` trong `diagnose_tuning_events.csv`: seed 286510 (trình xem `--index 0`, `results/view_tuning0_normal.html` sinh lúc 11:40 bằng cấu hình C), giây 5.4, người 4, ID 13 → 16, mất dấu 4 khung, robot không quay. Mở trình xem và bước từng khung t = 4.9 → 5.4 s, kết hợp với một script chỉ đọc trạng thái track:
  - Người 4 ở xa (box cao khoảng 65 px) đi sang trái khoảng −35 px/s, rồi đi ra sau người 19.
  - t = 5.0 s: detection của người 4 bị che một phần, điểm 0.38 (tầng 2 ByteTrack vẫn ghép được với track 13). Nhưng box bị che đã kéo vận tốc ước lượng từ −33 xuống −21 px/s.
  - t = 5.1–5.3 s: không có detection nào khớp người 4 (detection gần nhất là của người 19, IoU 0.10). Track 13 coast với vận tốc bị ước lượng thiếu, box tụt lại phía sau và phình ra (h 66 → 70).
  - t = 5.4 s: người 4 lộ ra, detection điểm 0.82. IoU giữa detection và box dự đoán của track 13 chỉ còn **0.18 < 0.2**, nên gate loại cặp này. Trong khi đó khoảng cách ngoại hình giữa track 13 và detection chỉ là **0.043**, tức gần như chắc chắn cùng một người. `fuse_appearance` giữ `INF_COST` cho cặp đã bị gate IoU loại, nên ngoại hình không cứu được. Detection chưa ghép điểm 0.82 ≥ `new_thresh` sinh track 16, và với `n_init 1` track này được xuất ngay.
- **Tracker cần thêm thông tin gì.**
  1. Một gate biết độ bất định: IoU bỏ qua P, nên track đã coast 4 khung (P lớn) vẫn bị đòi IoU ≥ 0.2 như track vừa update. Gate Mahalanobis trên tâm box, hoặc nới `min_iou` theo `time_since_update`, sẽ giữ được cặp này.
  2. Cho ngoại hình được "mở" gate với track đang coast, như tầng ghép theo ngoại hình của DeepSORT (matching cascade).
  3. Không update vận tốc bằng box bị che, hoặc tăng R cho detection điểm thấp: box bị che cho phép đo tâm lệch, làm hỏng vận tốc.

  Với nhóm `reentry_30plus`, track đã bị xoá nên cần một bộ nhớ ngoại hình dài hạn. Tôi thử điều này ở D.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép `predictions.D.text`):

  > Giả thuyết: bật re-ID dài hạn (một thay đổi: reid_memory 100 khung = 10 s, reid_dist 0.15 giữ mặc định) trên cấu hình chọn ở C sẽ giảm IDSW và tăng IDF1, AssA, HOTA (tuning rồi eval, normal và dense, trung bình 4 seed). Cơ chế: diagnose cho thấy 170/431 lần đổi ID là reentry_30plus, phần lớn khi robot quay (người ra khỏi khung > 3 s, track confirmed bị xoá sau max_age 30); gallery giữ đặc trưng EMA của track đã xoá nên khi người đó quay lại, reid_lookup trả ID cũ thay vì mở ID mới. Không sửa được nhóm gap_2_29 (track chưa bị xoá, lỗi do gate IoU). Rủi ro: hai người mặc giống nhau (lookalike) và ma-nơ-canh có thể lấy nhầm ID cũ, nhất là ở dense, nên mức cải thiện ở dense có thể nhỏ hơn.

- **Các lần thử trên tuning.** Cả bốn lần đều chỉ đổi một khoá `reid_memory`, các khoá khác giữ theo cấu hình C. HOTA tuning (trung bình 4 seed), C-chosen là 0.3925 normal / 0.3467 dense:

  | nhãn | thay đổi | HOTA tuning normal | HOTA tuning dense |
  |---|---|---:|---:|
  | reid-30 | `reid_memory: 30` (3 s) | 0.4166 | 0.3646 |
  | reid-100 | `reid_memory: 100` (10 s) | 0.4474 | 0.3836 |
  | reid-300 | `reid_memory: 300` (30 s) | 0.4846 | 0.4112 |
  | reid-600 | `reid_memory: 600` (60 s, cả chuỗi) | 0.4916 | 0.4182 |

  HOTA tăng đơn điệu theo độ dài bộ nhớ, và chậm lại sau 300 khung. Chọn `reid-600` vì có HOTA tuning cao nhất ở cả normal và dense. Giả thuyết ghi trước dùng giá trị 100. Tôi giữ đúng **một khoá**, quét giá trị trên tuning, rồi chạy `--final` một lần với nhãn tốt nhất trên tuning.
- **Thay đổi** (`configs/reid-600.json`): `{"reid_memory": 600}`. Cấu hình đầy đủ là `{q 2.4, r 0.03, appearance true, cmc true, n_init 1, max_age 30, reid_memory 600}`.

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.3925 | 0.3467 | 0.4334 | 0.3767 | 87.5 |
| của bạn (reid-600) | 0.4916 | 0.4182 | 0.5115 | 0.4469 | 62.0 |

Chi tiết eval (trung bình 4 seed), C-chosen → reid-600:

- normal: AssA 0.3026 → 0.4211, IDF1 0.4623 → 0.6059, MOTA 0.7019 → 0.7071, DetA 0.6232 → 0.6230, FP 9.25 → 9.25, FN 1426.5 → 1426.5.
- dense: AssA 0.2531 → 0.3564, IDF1 0.4196 → 0.5476, IDSW 150.75 → 113.25, MOTA 0.628 → 0.6333.

- **Kết luận và cơ chế.** Giả thuyết đúng trên cả tuning và eval, ở cả hai mật độ: HOTA eval +0.0781 (normal), +0.0702 (dense). IDSW eval normal −25.5, IDF1 +0.144.
  - Cơ chế đúng như dự đoán: re-ID chỉ đổi **ID** gắn cho track mới, không đổi box hay việc track nào được xuất. FP và FN giống hệt nhau, DetA gần như không đổi, nên toàn bộ phần tăng nằm ở AssA và IDF1.
  - Nó sửa nhóm `reentry_30plus` (39 % số lần đổi ID trong `diagnose`): người ra khỏi khung khi robot quay, bị xoá sau 3 s, rồi quay lại và lấy lại ID cũ.
  - Dense tăng ít hơn normal một chút (+0.0702 so với +0.0781), khớp rủi ro đã nêu: cảnh đông có nhiều ứng viên trong gallery hơn nên dễ lấy nhầm.
  - Bộ nhớ dài (600 khung) tốt hơn 100 khung. Trong một chuỗi 60 s với 30 người, mỗi người có ngoại hình riêng (khoảng cách giữa người khác nhau lớn hơn nhiều so với `reid_dist 0.15`), nên giữ gallery lâu ít gây hại. Ngoại lệ là các cặp lookalike, xem mục 8.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao:

1. **Thí nghiệm C, `n_init 1` so với `n_init 3`** (eval, normal, trung bình 4 seed): MOTA tăng mạnh 0.6610 → 0.7019 (+0.041), nhưng IDF1 không đổi (0.4627 → 0.4623) và IDSW còn tăng 79.5 → 87.5. MOTA = 1 − (FN + FP + IDSW)/GT: FN giảm 214, IDSW chỉ tăng 8, nên MOTA "thấy" một tracker tốt hơn hẳn. IDF1 ghép mỗi người với **một** ID cho cả chuỗi. Các track xuất sớm hơn đều là ID mới, ngắn, không thuộc ID chính của người đó, nên chúng làm tăng IDTP cho ID phụ nhưng không tăng phần được tính trong ghép toàn cục. IDF1 vì vậy đứng yên. HOTA nằm giữa (+0.013), vì tăng nhờ DetA còn AssA gần như không đổi.
2. **Thí nghiệm D, re-ID dài hạn** (eval, normal): IDF1 tăng 0.4623 → 0.6059 (+0.144) và HOTA +0.078, nhưng MOTA chỉ tăng 0.7019 → 0.7071 (+0.005). MOTA chỉ trừ 1 cho mỗi lần đổi ID, và 25.5 lần IDSW ít hơn là rất nhỏ so với tổng GT. IDF1 và AssA thì thưởng việc **cả quãng đường** sau khi quay lại được tính cho ID cũ, nên một lần nối đúng có thể "cứu" hàng trăm detection.

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

- `reid_lookup` qua `test_bonus_reid_lookup`, nằm trong 27 test đã qua. Cài đặt: chuẩn hoá `det_emb`, tính `1 − cos` với mọi phần tử gallery (đặc trưng EMA đã chuẩn hoá), lấy nhỏ nhất, và trả `track_id` nếu ≤ `max_dist`, ngược lại `None`.
- Bật `reid_memory` trong D (mục 6). IDSW, IDF1, HOTA eval trung bình 4 seed:
  - normal: IDSW 87.5 → 62.0, IDF1 0.4623 → 0.6059, HOTA 0.4334 → 0.5115.
  - dense: IDSW 150.75 → 113.25, IDF1 0.4196 → 0.5476, HOTA 0.3767 → 0.4469.
- **Soi trường hợp hai người mặc giống nhau.** Tôi chạy lại cấu hình reid-600 trên 4 seed **tuning** bằng script phân tích riêng, chỉ đọc và không ghi vào `results/`. Script ghi lại mỗi lần `reid_lookup` trả về ID cũ, rồi so người (GT, IoU ≥ 0.5) mà ID đó đang phủ trước khi bị xoá với người mà nó phủ khi được lấy lại. Mỗi seed có 2 cặp lookalike (normal: (0,1), (24,25); dense: (0,1), (36,37)).

  | tuning, tổng 4 seed | số lần lấy lại ID | đúng người | sai người | không xác định | sai giữa hai người lookalike |
  |---|---:|---:|---:|---:|---:|
  | normal | 225 | 173 | 19 | 33 | 7 |
  | dense | 307 | 236 | 30 | 41 | 7 |

  "Không xác định" là trường hợp box lúc lấy lại hoặc trước khi xoá không trùng người nào với IoU ≥ 0.5, ví dụ người ở rìa vùng chấm hoặc ma-nơ-canh. Trong các lần xác định được, re-ID đúng khoảng 90 % (173/192 normal, 236/266 dense).

  Lỗi tập trung ở lookalike: chỉ 4 trong khoảng 30 người (13 %) thuộc một cặp mặc giống nhau, nhưng chiếm 7/19 (37 %) số lần lấy nhầm ở normal. Hai vector ngoại hình của một cặp twin gần nhau hơn `reid_dist 0.15`, nên gallery không phân biệt được: người B quay lại có thể lấy ID của người A. Lỗi này làm IDF1 bị trừ ở cả hai người, và cũng giải thích vì sao cột `lookalike` của `diagnose` không về 0. Nó không đủ lớn để xoá phần tăng (HOTA eval +0.078), nhưng là giới hạn thật của re-ID chỉ dựa vào ngoại hình.

  Cách sửa (chưa cài đặt): thêm ràng buộc không gian–thời gian vào `reid_lookup`, ví dụ người quay lại phải xuất hiện gần chỗ track bị mất xét theo yaw của robot. Hoặc khi hai phần tử gallery cùng gần với detection, từ chối lấy lại ID (kiểm tra tỉ số khoảng cách gần nhất / gần nhì).
