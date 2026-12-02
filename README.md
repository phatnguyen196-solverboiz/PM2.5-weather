# PM2.5-weather

Hệ thống dự báo bụi mịn **PM2.5 đa chân trời (`+6h / +12h / +24h`)**, ước lượng bất định (**P10–P90**) và giám sát **trượt phân phối theo mùa (Seasonal Data & Concept Drift)** cho 3 đô thị lớn Việt Nam (**Hà Nội, TP.HCM, Đà Nẵng**).

Dự án xây dựng trên nền data engine tự viết **[crawlkit](https://github.com/phatnguyen196-solverboiz/crawlkit)** (tách biệt rõ tầng thu thập dữ liệu và tầng ML).

```mermaid
flowchart LR
  subgraph Data["Data Layer (crawlkit + DuckDB)"]
    BF["Historical Backfill (2023–2026)<br/>~103k hourly rows / table"] --> U["DuckDB Unified View<br/>dedup by (city, time)"]
    CR["Daily crawlkit run<br/>air_quality + meteo adapters"] --> U
  end
  subgraph ML["ML Layer (pm25_weather)"]
    U --> F["Point-in-Time Features (64)<br/>strict <= t lags + NWP t+h"]
    F --> CV["Purged Walk-Forward CV<br/>6 folds · horizon purge gap"]
    CV --> M["LightGBM Point + P10/P90<br/>vs Persistence / Seasonal / Ridge"]
    M --> R["Error Analysis · PSI Drift · Plots"]
    M --> P["Live Forecast + EPA Alert"]
  end
```

---

## Điểm khác biệt so với bài toán dự báo đại trà

- **Tự chủ nguồn dữ liệu 2 lớp (Zero Train–Serve Skew):** Dùng chung 2 adapter `crawlkit` ([adapters/air_quality.py](adapters/air_quality.py), [adapters/meteo.py](adapters/meteo.py)) cho cả backfill lịch sử (2023–2026) lẫn crawl hằng ngày; 8 biến khí tượng và 7 biến chất lượng không khí khớp schema 100% giữa tập train và lúc dự báo live.
- **Chống Data Leakage tuyệt đối:** Lưới thời gian 1 giờ chuẩn hóa theo từng thành phố; toàn bộ lag/rolling chất ô nhiễm bị ràng buộc chặt `<= t` (đã có unit test nhiễu hóa tương lai trong [tests/test_pipeline.py](tests/test_pipeline.py)); Walk-Forward CV có **purge gap đúng bằng `horizon` giờ** giữa `train_end` và `val_start`.
- **Đánh giá gắn với vận hành:** Ngoài MAE/RMSE/R², đo trực tiếp **Spike Alert F1** theo ngưỡng **US EPA** (USG `≥ 35.5 µg/m³` và Unhealthy `≥ 55.5 µg/m³`) và độ phủ khoảng tin cậy **P10–P90**.
- **Đo lường Seasonal Concept Drift bằng thí nghiệm thật:** Tính PSI giữa mùa mưa (tháng 5–9) và mùa đông Hà Nội (tháng 11–3) và kiểm chứng sự sụt giảm hiệu năng khi đem mô hình mùa mưa đi dự báo mùa đông.

---

## Kết quả thực nghiệm (103.000+ giờ thật, 2023–2026)

### 1. So sánh 4 mô hình qua 6 fold Walk-Forward CV (toàn bộ 3 thành phố)

| Chân trời | Mô hình | MAE (µg/m³) | RMSE | R² | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) | Phủ P10–P90 |
|---|---|---:|---:|---:|---:|---:|---:|
| **+6h** | Persistence (`y_t`) | 12.11 | 20.16 | 0.294 | 0.653 | 0.512 | — |
| **+6h** | Seasonal 24h | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| **+6h** | Ridge | 9.00 | 13.78 | 0.670 | 0.770 | 0.663 | — |
| **+6h** | **LightGBM** | **7.19 (-40.6%)** | **11.36** | **0.776** | **0.800** | **0.754** | **73.8%** |
| **+12h** | Persistence (`y_t`) | 15.69 | 25.34 | -0.116 | 0.549 | 0.325 | — |
| **+12h** | Seasonal 24h | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| **+12h** | Ridge | 9.95 | 15.00 | 0.609 | 0.748 | 0.617 | — |
| **+12h** | **LightGBM** | **8.21 (-47.7%)** | **12.74** | **0.718** | **0.784** | **0.712** | **73.0%** |
| **+24h** | Persistence (`y_t`) | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| **+24h** | Seasonal 24h | 13.40 | 21.99 | 0.160 | 0.626 | 0.472 | — |
| **+24h** | Ridge | 10.00 | 15.16 | 0.601 | 0.749 | 0.620 | — |
| **+24h** | **LightGBM** | **8.45 (-23.7%)** | **13.16** | **0.699** | **0.772** | **0.700** | **72.9%** |

Theo từng thành phố ở chân trời **+24h**:
- **Hà Nội:** Persistence MAE `18.97` → LightGBM **`13.45` (-29.1%)**, Spike F1 **`0.830`**
- **TP.HCM:** Persistence MAE `8.70` → LightGBM **`6.89` (-20.8%)**, Spike F1 **`0.674`**
- **Đà Nẵng:** Persistence MAE `5.58` → LightGBM **`5.01` (-10.2%)**, Spike F1 **`0.501`**

![So sánh MAE qua các chân trời](reports/figures/horizon_comparison.png)

### 2. Đợt ô nhiễm đỉnh tại Hà Nội (+24h kèm dải bất định P10–P90)

![Đợt ô nhiễm đỉnh tại Hà Nội](reports/figures/hanoi_forecast_episode.png)

### 3. Yếu tố khí tượng dẫn dắt (+24h)

Sau trạng thái hiện tại (`pm2_5_now`, `pm2_5_lag_1`), các biến vật lý có đóng góp lớn nhất là **tốc độ gió dự báo (`fc_wind_speed`, 4.45%)**, **thành phần hướng gió Bắc–Nam (`fc_wind_u`, 2.15%)**, **chu kỳ mùa (`target_doy_sin/cos`, 4.24%)**, **tổng lượng mưa rửa trôi (`fc_precip_sum_h`, 1.76%)** và **tỷ lệ bụi mịn/thô (`pm_fine_ratio`, 1.71%)**.

![Top 15 đặc trưng quan trọng nhất](reports/figures/feature_importance.png)

### 4. Phân tích Seasonal Concept Drift tại Hà Nội

So sánh giữa mùa mưa (tháng 5–9) và mùa đông (tháng 11–3), các biến khí tượng dịch chuyển rất mạnh (`pressure_now` PSI = `4.13`, `temp_now` PSI = `3.49`, `precip_roll_24` PSI = `1.31`). Khi giữ lại tập kiểm định mùa đông Hà Nội (`2026-11-01` → `2026-12-02`, 768 giờ):

| Tập huấn luyện | Số giờ train | MAE (µg/m³) | RMSE | Bias | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) |
|---|---:|---:|---:|---:|---:|---:|
| Chỉ mùa mưa (May–Sep) | 14,016 | 19.19 | 23.54 | +17.21 | 0.608 | 0.583 |
| **Đa mùa (tất cả lịch sử trước đó)** | 32,160 | **12.53** | **16.61** | +8.08 | **0.700** | **0.660** |

Mô hình chỉ học mùa mưa bị **tăng +53.1% MAE** khi triển khai vào đầu mùa đông — minh chứng rõ tại sao cần backfill đa mùa và giám sát PSI liên tục.

![Trượt phân phối theo mùa tại Hà Nội](reports/figures/seasonal_drift.png)

---

## Error Analysis & Hạn chế hiện tại

Chi tiết đầy đủ xem tại [reports/evaluation.md](reports/evaluation.md) và [reports/drift.md](reports/drift.md). Một số hạn chế rút ra từ phân tích lỗi:

1. **Co về trung bình ở đỉnh cực đoan (`≥ 55.5 µg/m³`):** Ở nhóm Unhealthy, LightGBM giảm MAE từ `30.70` xuống `22.59` nhưng vẫn có thiên lệch dự đoán thấp (`bias = -16.40`), đặc biệt ở các đợt ô nhiễm đột biến ban đêm vượt `180–210 µg/m³` tại Hà Nội khi gió yếu (~5 km/h).
   - *Hướng cải thiện:* biến đổi mục tiêu `log1p(pm2_5)`, dùng loss bất đối xứng cho vùng cực trị, và ghép thêm tín hiệu đốt rơm rạ / cháy rừng vệ tinh (NASA FIRMS).
2. **Giả định Perfect-Prog cho khí tượng lịch sử:** Backfill lịch sử dùng thời tiết tái phân tích ERA5 (`archive-api`) tại `t + h`, còn thực tế vận hành dùng dự báo thời tiết (`api.open-meteo.com`). Độ lệch giữa 2 nguồn có thể định lượng trực tiếp bằng Open-Meteo `previous-runs-api`.
3. **Độ phủ khoảng P10–P90 (~73% so với mục tiêu 80%):** Quantile regression có xu hướng hơi hẹp ở đuôi phân phối; có thể hiệu chỉnh bằng **Conformal Prediction (CQR)** trên fold gần nhất để đạt độ phủ chuẩn 80%.

---

## Cách chạy lại toàn bộ dự án

```bash
git clone https://github.com/phatnguyen196-solverboiz/PM2.5-weather
cd PM2.5-weather
pip install -e ".[dev]"

# 1. Backfill 2023–nay + cập nhật bản live qua crawlkit
pm25 backfill --start 2023-01-01
crawlkit run
crawlkit export

# 2. Huấn luyện Walk-Forward CV, tính drift và xuất biểu đồ
pm25 train
pm25 drift
pm25 plots

# 3. Dự báo live (+6h / +12h / +24h), kèm so sánh với Open-Meteo
pm25 predict
# Thêm --alert để gửi cảnh báo Telegram khi dự báo >= 55.5 ug/m3

# 4. Kiểm thử (chống leakage, purge gap, PSI, end-to-end)
ruff check .
pytest -q
```

---

## Cấu trúc thư mục

```text
PM2.5-weather/
├── crawlkit.yaml                 # Cấu hình project cho crawlkit
├── adapters/
│   ├── air_quality.py            # Adapter crawlkit (live + historical_url backfill)
│   └── meteo.py                  # Adapter crawlkit (8 biến khí tượng khớp train/serve)
├── pm25_weather/
│   ├── backfill.py               # Tải lịch sử theo năm dùng chính parser của adapter
│   ├── features.py               # DuckDB union + 64 feature point-in-time (zero leakage)
│   ├── splits.py                 # Purged expanding-window walk-forward CV
│   ├── metrics.py                # MAE/RMSE/R2 + EPA Spike F1 + P10–P90 coverage
│   ├── train.py                  # Benchmark 4 mô hình + Error Analysis + lưu model
│   ├── drift.py                  # PSI theo mùa + thí nghiệm Cross-Season Concept Drift
│   ├── plots.py                  # Xuất 4 biểu đồ đánh giá & drift
│   ├── predict.py                # Dự báo live + cảnh báo Telegram
│   └── cli.py                    # CLI `pm25`
├── reports/                      # Báo cáo evaluation.md, drift.md, JSON và figures/
├── tests/test_pipeline.py        # Test chống data leakage, purge gap & synthetic E2E
└── .github/workflows/            # CI (ruff + pytest) & daily crawlkit cron
```
