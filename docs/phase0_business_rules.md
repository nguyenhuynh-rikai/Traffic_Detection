# Phase 0 - Quy tắc nghiệp vụ và annotation

## 1. Mục tiêu

Tài liệu này khóa cách hiểu class và cách đếm trước khi triển khai ByteTrack, rider association hoặc fine-tune. Detector ở Phase 1-3 vẫn phát hiện các vật thể vật lý riêng; chưa dùng bbox composite rider.

## 2. Class nghiệp vụ

| Class | Detect/tracking | Điều kiện được đếm khi qua line |
|---|---|---|
| `person` | Người đi bộ, đứng hoặc di chuyển | Không phải rider đã được association với bicycle/motorcycle |
| `bicycle` | Xe đạp có hoặc không có rider | Chỉ khi có rider được xác nhận |
| `motorcycle` (`bike` trên UI) | Xe máy có hoặc không có rider | Chỉ khi có rider được xác nhận |
| `car` | Car, bus, truck và van | Đếm theo track phương tiện |

## 3. Các trường hợp đã chốt

- Người đang lái bicycle/motorcycle: đếm phương tiện một lần, không đếm rider vào `person`.
- Một phương tiện có nhiều người: vẫn chỉ đếm một phương tiện.
- Người dắt bicycle/motorcycle: đếm `person`; phương tiện chỉ detect/tracking và không count.
- Bicycle/motorcycle không có rider: vẫn detect/tracking nhưng `countable=False`.
- Người đứng hoặc đi gần phương tiện nhưng không cùng chuyển động: giữ là `person`.
- Bus, truck và van được remap về `car` ở tầng nghiệp vụ.
- Vật thể bị che khuất nặng có thể bị miss; vật thể rõ ràng phải được ưu tiên recall.

## 4. Quy tắc annotation cho tập đánh giá

- Bbox bám sát vật thể vật lý: person, bicycle, motorcycle hoặc vehicle.
- Không tạo union bbox rider + vehicle trong Phase 0.
- Mỗi vật thể giữ một `track_id` xuyên suốt clip khi còn nhận diện được danh tính.
- Person đang lái xe ghi `rider_vehicle_track_id` bằng track ID của phương tiện.
- Person dắt xe không ghi association rider.
- Đánh dấu `occluded=1` khi bbox bị che nhưng vẫn xác định được vật thể.
- Crossing event dùng bottom-center của bbox phương tiện; person dùng bottom-center bbox person.
- Thứ tự hai đầu line quyết định hướng `in` và `out`, phải được ghi riêng cho từng video.

## 5. Tách tập đánh giá

```text
dev
  Dùng chỉnh confidence, rider zone, association score và TTL.

holdout
  Chỉ dùng báo cáo cuối. Không điều chỉnh tham số dựa trên kết quả tập này.
```

Không đưa các frame hoặc clip trong `data/evaluation/` vào dataset training.

## 6. Trạng thái dữ liệu hiện tại

- Hai video trong `data/test/` là video YouTube thử nghiệm, chỉ phù hợp làm `dev` tạm thời.
- Chưa có video đúng camera/domain khách hàng.
- Tập holdout và crossing line chính thức phải chờ video khách hàng được cung cấp.

Phase 0 chỉ đạt gate đầy đủ khi có clip đúng domain chứa rider, pedestrian gần xe và chuyển động cắt line theo hai hướng.
