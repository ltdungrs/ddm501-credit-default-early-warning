# Kịch bản demo 15–20 phút

Tổng thời gian dự kiến 18 phút, chưa tính hỏi đáp; nhóm chưa bấm giờ tập thử. Người trình bày từng phần: [nhóm phân công].

## Chuẩn bị trước giờ demo

Lần bật đầu tiên MLflow mất khoảng 2,5 phút để tạo cơ sở dữ liệu. Chạy trước ít nhất 15 phút, trong thư mục dự án, bằng Git Bash. `$API_KEY` là khoá trong file cấu hình cục bộ.

```bash
export API_KEY=<khoá của nhóm>
docker compose up -d --build
docker compose run --rm pipeline python -m pipeline.run
docker compose restart api
curl -s localhost:28000/ready          # phải thấy "status":"ready"
```

Mở sẵn bốn tab: Swagger (`localhost:28000/docs`), MLflow (`localhost:25000`), Prometheus Alerts (`localhost:29090/alerts`), Grafana
(`localhost:23000`, dashboard Credit). Mở sẵn slide. Nếu mạng hoặc máy hỏng, dùng ảnh trong `results/screenshots/`.

## Kịch bản

| Phút | Phần | Làm gì | Câu cần nói |
|---|---|---|---|
| 0–2 | Bài toán | Slide 2–3 | Cán bộ không gọi được cho mọi khách; hệ thống xếp thứ tự, con người quyết định. |
| 2–4 | Kiến trúc | Slide 4 | Huấn luyện và phục vụ chỉ gặp nhau ở một thư mục, nên MLflow tắt thì API vẫn chạy. |
| 4–7 | Mô hình | Slide 5–8; MLflow: danh sách lần chạy | Hơn logistic rõ về xếp hạng; về chi phí thì chưa chắc chắn. |
| 7–9 | Cổng duyệt | Demo 1 | Mô hình học nhãn xáo trộn không thể lên phục vụ. |
| 9–11 | API | Demo 2 | Gửi giới tính thì bị từ chối. |
| 11–15 | Giám sát | Demo 3 | Dữ liệu đổi thì cảnh báo kêu, dù chưa có nhãn. |
| 15–17 | AI có trách nhiệm | Slide 12–13 | Có chênh lệch theo học vấn; thử giảm nhưng chưa thành công. |
| 17–18 | Giới hạn | Slide cuối | Dữ liệu Đài Loan 2005, chi phí giả định, chưa thử trên macOS. |

### Demo 1: cổng duyệt chặn mô hình hỏng

```bash
docker compose run --rm pipeline python -m pipeline.run --shuffle-labels
```

Chỉ vào các dòng `FAIL`, rồi mở MLflow, mục Models: bản mới có nhãn `gate: failed`, nhãn `champion` vẫn ở bản cũ.

### Demo 2: dự đoán, giải thích, từ chối

Trên Swagger, bấm Authorize, nhập khoá, rồi:

1. `/predict` với ví dụ có sẵn: chỉ xác suất, ngưỡng, quyết định `review`, phiên bản mô hình.
2. `/explain` cùng khách: nhóm "late payments" đẩy điểm lên nhiều nhất.
3. Thêm `"sex": 2` vào ví dụ: nhận 422, trường không được phép.

### Demo 3: cảnh báo trôi dữ liệu

```bash
docker compose run --rm pipeline python -m pipeline.simulate_traffic --help      # xem các kịch bản
docker compose run --rm pipeline python -m pipeline.simulate_traffic --seconds 60
docker compose run --rm pipeline python -m pipeline.simulate_traffic --seconds 120 --shift bills
```

Mở Grafana. Lệnh thứ hai làm PSI của tỉ lệ dùng hạn mức vượt 0,2; khoảng 50 giây sau `DataDrift` chuyển sang đỏ. Trong lúc chờ, giải thích PSI là gì.
Chạy lại lệnh thứ nhất để cảnh báo tắt. Nói rõ đây là dữ liệu **mô phỏng**.

## Câu hỏi có thể gặp

- **Vì sao không dùng ngưỡng 0,5?** Bỏ sót được giả định đắt gấp 5 lần xem nhầm, nên ngưỡng rẻ nhất là 0,16. Dùng 0,5 thì chi phí cao hơn 36%.
- **46% khách bị xem xét có quá nhiều không?** Nhiều, và do giả định 5:1. Với 2:1, ngưỡng lên 0,32. Ngân hàng phải đo chi phí thật.
- **Vì sao không dùng logistic cho đơn giản?** Hoàn toàn có thể. LightGBM xếp hạng tốt hơn, nhưng mức tiết kiệm chi phí so với logistic chưa chắc chắn.
- **Bỏ giới tính là đã công bằng?** Không. Vì vậy nhóm vẫn đo theo giới tính, tuổi, học vấn, hôn nhân.
- **Cảnh báo trôi kêu thì huấn luyện lại ngay?** Không. Trong mô phỏng, chất lượng gần như không đổi. Kiểm tra nguồn dữ liệu trước.
- **CI đã chạy chưa?** Rồi. Lần chạy đầu trên GitHub ngày 27/12/2026 đạt cả ba bước; mở tab Actions của kho để xem.
