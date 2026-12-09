# IntroAI_2026.1

## Phân loại tiêu đề YouTube với Linear SVM, RBF SVM và XGBoost

Ba mô hình dự đoán nhãn clickbait từ nội dung tiêu đề. Chạy các lệnh sau tại thư mục gốc của repo bằng Python 3.13.

```shell
python -m pip install -r final_models/requirements.txt
python -m final_models.train --eda-only
python -m final_models.train
```

Lệnh đầu tiên cài các thư viện. Lệnh thứ hai in thống kê chất lượng dữ liệu, phân bố nhãn theo tập và đặc điểm cách viết theo nhãn trên tập train. Lệnh cuối chạy lại EDA, huấn luyện cả ba mô hình và lưu pipeline cùng bảng điểm vào `final_models/artifacts/` trên máy. Mặc định chương trình đọc `Final_data.csv` ở thư mục gốc. Chọn file khác bằng `--data <đường-dẫn-CSV>`. Bốn cột cần có là `video_id`, `channel_id`, `title` và `final_label` (0 hoặc 1).

| Mô hình | Đặc trưng | Cấu hình đã chọn |
|---|---|---|
| Linear SVM | TF-IDF thưa trên n-gram ký tự 2–5, chuẩn hóa chữ thường | `C=0.03`, `class_weight="balanced"` |
| RBF SVM | 156 đặc trưng từ hai biểu diễn ký tự và các thống kê cách viết | `C=3`, `gamma=0.0025` |
| XGBoost | 252 đặc trưng, gồm 156 đặc trưng trên và 96 thành phần SVD của TF-IDF từ | 300 cây, `max_depth=4`, `learning_rate=0.1` |

Các cấu hình trên được chốt qua hai lượt kiểm định chéo theo kênh trên tập train. Khi chạy lại, chương trình chia tập theo kênh với seed 42, bỏ tiêu đề rỗng và lọc các tiêu đề trùng giữa các tập sau khi chuẩn hóa Unicode, chữ hoa/thường và khoảng trắng. Khi chấm validation, các bộ TF-IDF, SVD, scaler và mô hình đều được fit trên train. Khi chấm test, chương trình fit lại từ đầu trên train + validation. Tập test này đã được dùng trong các thử nghiệm trước.

Để huấn luyện riêng một mô hình rồi dự đoán cho một tiêu đề mới, thay `rbf_svm` bằng `linear_svm` hoặc `xgboost` nếu cần.

```shell
python -m final_models.train --model rbf_svm
python -m final_models.train --model rbf_svm --predict "How to fold a paper boat"
```

Mã nguồn gồm [EDA và chia tập](final_models/data_preparation.py), [tiền xử lý và trích xuất đặc trưng](final_models/features.py) và [huấn luyện, đánh giá, dự đoán](final_models/train.py).
