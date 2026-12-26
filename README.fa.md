<div dir="rtl">

# مربی هوشمند تمرینات با YOLO Pose

دستیار هوشمند تمرینات ورزشی مبتنی بر بینایی ماشین که با استفاده از وب‌کم، **YOLO Pose** و **OpenCV** تکرارهای حرکت نشر جانب (Lateral Raise) را می‌شمارد و به‌صورت زنده بازخورد اصلاح فرم ارائه می‌دهد.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Pose%2026n-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-HUD%20%26%20Video-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

[English](README.md) | **فارسی**

---

## ویژگی‌های کلیدی

- **تشخیص ۲ بعدی اسکلت بالاتنه با YOLO Pose:** استخراج ۱۷ نقطه کلیدی COCO با مدل `yolo26n-pose.pt` (`max_det=1`، `imgsz=320`) با تمرکز روی مفاصل بالاتنه (شانه، آرنج، مچ و لگن).
- **شمارش تکرار با Hysteresis State Machine:** استفاده از ماشین حالت دوآستانه‌ای (`DOWN` ← `UP` ← `DOWN`) تا لرزش زاویه در اطراف آستانه باعث شمارش اشتباه نشود.
- **مربی زنده اصلاح فرم:** تشخیص و هشدار لحظه‌ای برای **ارتفاع بیش از حد (Over-raising)**، **خمیدگی آرنج (Bent Elbows)**، **عدم تقارن چپ و راست (Asymmetry)** و **سرعت بیش از حد تکرار (Too Fast)**.
- **رابط کاربری HUD شیشه‌ای:** نمایش پنل‌های نیمه‌شفاف، اسکلت هوشمند با رنگ‌بندی بر اساس فرم، کمان زاویه شانه، نوار پیشرفت، نمودار زنده موج زاویه (**ANGLE WAVE**) و نرخ فریم (FPS).
- **کارت خلاصه پایان تمرین:** نمایش تعداد کل تکرارها، تکرارهای صحیح، درصد دقت فرم، میانگین تمپو، میانگین تقارن و پرتکرارترین خطا هنگام خروج.

---

## نکات مهندسی و معماری

- **ساختار ۴ ماژوله (Separation of Concerns):** تفکیک تمیز بین `pose_detector.py` (استنتاج و استخراج نقاط)، `exercise_analyzer.py` (تحلیل زاویه، ماشین حالت و آمار)، `hud_renderer.py` (رندر HUD شیشه‌ای و نمودار با OpenCV) و `main.py` (حلقه وب‌کم و کنترل‌ها).
- **لگن مجازی (Virtual Hip Fallback):** اگر لگن کاربر از کادر دوربین خارج شود، سیستم به‌صورت خودکار یک نقطه لگن مجازی زیر شانه (`y + 100px`) می‌سازد تا محاسبه زاویه بدون وقفه ادامه پیدا کند.
- **هموارسازی EMA و Debouncing پنج‌فریمی:** استفاده از فیلتر میانگین متحرک نمایی (`alpha=0.4`) روی زاویه‌های خام و شرط پایداری خطا در **۵ فریم متوالی** پیش از ثبت خطای تکرار، برای حذف نویز و خطاهای تک‌فریمی.
- **مدیریت تصویر آینه‌ای (`mirrored=True`):** تصویر وب‌کم به‌صورت افقی برگردانده می‌شود و کانال‌های چپ و راست خروجی YOLO جابه‌جا می‌شوند تا بازخوردهایی مثل _«Raise LEFT arm higher»_ دقیقاً با دست واقعی کاربر مطابقت داشته باشد.

### ساختار پروژه

<div dir="ltr">

```text
lateral-raise-ai-coach/
├── main.py                # Webcam loop, FPS counter, CLI logs, keyboard controls
├── pose_detector.py       # YOLO Pose inference & 2D COCO keypoint extraction
├── exercise_analyzer.py   # Angles, EMA smoothing, hysteresis & form debouncing
├── hud_renderer.py        # Glassmorphism HUD, angle arcs, wave chart & summary card
└── requirements.txt       # Python dependencies
```

</div>

---

## نصب و اجرا (Quick Start)

<div dir="ltr">

```bash
git clone https://github.com/reza-hamedi/yolo-pose-coach.git
cd lateral-raise-ai-coach

python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

</div>

> **نکته:** در اولین اجرا، اگر فایل وزن مدل `yolo26n-pose.pt` در پوشه پروژه موجود نباشد، کتابخانه `ultralytics` آن را به‌صورت خودکار دانلود می‌کند.

---

## کنترل‌های کیبورد و آستانه‌ها

### کنترل‌های کیبورد

| کلید | عملکرد |
| :---: | :--- |
| `R` | ریست کردن شمارنده تکرار، تاریخچه و نمودار زنده |
| `D` | چاپ مختصات مفاصل دست و زاویه‌های هموارشده در ترمینال |
| `Q` | پایان تمرین و نمایش کارت خلاصه نهایی |

### آستانه‌های زاویه و فرم

| پارامتر | مقدار | توضیح |
| :--- | :---: | :--- |
| `down_threshold` | `30°` | آستانه پایین هیسترزیس برای شروع/اتمام تکرار (`DOWN`) |
| `up_threshold` | `75°` | آستانه بالا برای تأیید رسیدن به اوج حرکت (`UP`) |
| `over_raise_threshold` | `105°` | حداکثر زاویه مجاز پیش از ثبت خطای **Over-raising** |
| `min_elbow_angle` | `135°` | حداقل زاویه مجاز آرنج پیش از ثبت خطای **Bent Elbows** |
| `max_asymmetry` | `15°` | حداکثر اختلاف مجاز بین دست چپ و راست پیش از خطای **Asymmetry** |
| حداقل مدت تکرار | `1.0s` | تکرارهای سریع‌تر از ۱ ثانیه با خطای **Too Fast** ثبت می‌شوند |

---

## کاربردهای آینده (Future Improvements)

- **پشتیبانی از حرکات بیشتر:** توسعه معماری تحلیلگر برای پشتیبانی از حرکاتی مثل جلو بازو (Bicep Curls)، پرس سرشانه (Shoulder Press) و نشر جلو (Front Raises).
- **خروجی ONNX / OpenVINO:** تبدیل مدل `yolo26n-pose.pt` به فرمت‌های بهینه‌شده برای افزایش قابل‌توجه FPS روی پردازنده‌های CPU.
- **ذخیره تاریخچه تمرین در CSV:** ثبت جزئیات هر تکرار و خلاصه جلسات برای پیگیری روند پیشرفت در طول زمان.

---

## لایسنس

این پروژه تحت مجوز **MIT** منتشر شده است. برای جزئیات بیشتر فایل [LICENSE](LICENSE) را ببینید.

</div>
