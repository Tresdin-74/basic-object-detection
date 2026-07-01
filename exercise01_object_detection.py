
"""
  - سیستم تشخیص و شمارش خودکار اشیاء صنعتی
====================================================
هدف: شناسایی تمام اشیاء داخل یک تصویر (مثلاً سکه، پیچ، میوه و ...) بدون استفاده
از هیچ مدل یادگیری ماشینی، فقط با الگوریتم‌های کلاسیک پردازش تصویر.

خروجی‌ها:
 1) تصویری با bounding box رنگی دور هر شی + شماره‌گذاری روی هر شی
 2) پنل آماری در گوشه تصویر (تعداد کل، تعداد نرمال، تعداد معیوب)
 3) فایل CSV شامل: شماره، مساحت، موقعیت (x,y)، وضعیت (نرمال/معیوب)

تکنیک‌های استفاده‌شده:
 - Thresholding & Otsu
 - Morphological Operations (Open / Close)
 - Connected Components
 - Contour Analysis
"""

# ---------------------------------------------------------------
# وارد کردن کتابخانه‌های مورد نیاز
# ---------------------------------------------------------------
import cv2                      # کتابخانه اصلی پردازش تصویر
import numpy as np              # برای کار با آرایه‌ها و محاسبات عددی
import csv                      # برای ساخت فایل خروجی CSV
import os                       # برای مدیریت مسیر فایل‌ها

# ---------------------------------------------------------------
# تنظیمات قابل تغییر توسط کاربر
# ---------------------------------------------------------------
INPUT_IMAGE_PATH = "objects.jpg"        # مسیر تصویر ورودی (آن را با عکس خودتان جایگزین کنید)
OUTPUT_IMAGE_PATH = "objects_result.jpg"  # مسیر ذخیره تصویر خروجی
OUTPUT_CSV_PATH = "objects_report.csv"    # مسیر ذخیره فایل CSV
MIN_AREA_TO_KEEP = 50                   # کوچک‌ترین مساحتی که به‌عنوان یک شی واقعی در نظر می‌گیریم (حذف نویز)


def load_image(path):
    """
    این تابع تصویر را از مسیر داده‌شده می‌خواند.
    اگر فایل وجود نداشته باشد، خطا می‌دهد.
    """
    # خواندن تصویر با cv2.imread
    img = cv2.imread(path)

    # اگر تصویر خوانده نشد (None بود) یعنی مسیر اشتباه است
    if img is None:
        raise FileNotFoundError(f"تصویر در مسیر '{path}' پیدا نشد. لطفاً مسیر را اصلاح کنید.")

    # برگرداندن تصویر خوانده‌شده
    return img


def preprocess_image(img):
    """
    این تابع تصویر را برای مرحله Thresholding آماده می‌کند:
    1) تبدیل به سطح خاکستری
    2) حذف نویز با فیلتر گاوسی
    3) آستانه‌گذاری خودکار با Otsu
    4) عملیات مورفولوژیکی برای تمیزکردن ماسک
    """
    # تبدیل تصویر رنگی (BGR) به تصویر سطح خاکستری
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # حذف نویزهای ریز با فیلتر گاوسی قبل از آستانه‌گذاری
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # آستانه‌گذاری خودکار با روش Otsu
    # cv2.THRESH_BINARY_INV چون معمولاً اشیاء روشن‌تر یا تیره‌تر از پس‌زمینه هستند
    # و ما می‌خواهیم اشیاء سفید (255) و پس‌زمینه سیاه (0) شود
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # ساخت کرنل (هسته) برای عملیات مورفولوژیکی - یک مستطیل 3x3
    kernel = np.ones((3, 3), np.uint8)

    # عملیات Opening (اول Erosion سپس Dilation) برای حذف نویزهای ریز سفید روی پس‌زمینه
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # عملیات Closing (اول Dilation سپس Erosion) برای پر کردن حفره‌های کوچک داخل اشیاء
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2)

    # برگرداندن ماسک باینری نهایی
    return closing


def find_objects_with_connected_components(mask):
    """
    این تابع با استفاده از Connected Components تمام اشیاء جدا از هم را در ماسک پیدا می‌کند
    و اطلاعات هر شی (مساحت، مرکز، باکس) را برمی‌گرداند.
    """
    # اجرای الگوریتم Connected Components با آمار (stats) و مرکز هر ناحیه (centroids)
    # connectivity=8 یعنی همسایگی 8 پیکسلی در نظر گرفته می‌شود
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    objects_info = []  # لیستی برای ذخیره اطلاعات هر شی

    # برچسب 0 همیشه مربوط به پس‌زمینه است، بنابراین از 1 شروع می‌کنیم
    for label_id in range(1, num_labels):
        # استخراج آمار هر ناحیه: x, y, width, height, area
        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]
        area = stats[label_id, cv2.CC_STAT_AREA]

        # حذف نواحی بسیار کوچک که احتمالاً نویز هستند
        if area < MIN_AREA_TO_KEEP:
            continue

        # مرکز هر ناحیه (centroid)
        cx, cy = centroids[label_id]

        # اضافه کردن اطلاعات این شی به لیست خروجی
        objects_info.append({
            "bbox": (x, y, w, h),       # مستطیل دورتادور شی
            "area": area,               # مساحت شی به پیکسل
            "center": (int(cx), int(cy))  # مرکز شی
        })

    # برگرداندن لیست تمام اشیاء پیدا شده
    return objects_info


def classify_objects(objects_info):
    """
    این تابع بر اساس میانگین مساحت تمام اشیاء، هر شی را به دو دسته تقسیم می‌کند:
      - نرمال: مساحت نزدیک به میانگین
      - معیوب: خیلی کوچک یا خیلی بزرگ نسبت به میانگین (مثلاً خارج از بازه ۵۰٪ تا ۱۵۰٪ میانگین)
    """
    # اگر هیچ شی‌ای پیدا نشده باشد، خروجی خالی برمی‌گردانیم
    if len(objects_info) == 0:
        return objects_info, 0

    # استخراج مساحت تمام اشیاء در یک لیست
    areas = [obj["area"] for obj in objects_info]

    # محاسبه میانگین مساحت تمام اشیاء
    mean_area = float(np.mean(areas))

    # تعیین آستانه‌های پایین و بالا برای تشخیص شی معیوب
    lower_bound = mean_area * 0.5   # کمتر از نیمی از میانگین -> خیلی کوچک
    upper_bound = mean_area * 1.5   # بیشتر از 1.5 برابر میانگین -> خیلی بزرگ

    # بررسی هر شی و تعیین وضعیت آن
    for obj in objects_info:
        if obj["area"] < lower_bound or obj["area"] > upper_bound:
            obj["status"] = "defective"   # معیوب
        else:
            obj["status"] = "normal"      # نرمال

    # برگرداندن لیست به‌روزشده و میانگین مساحت
    return objects_info, mean_area


def draw_results(img, objects_info):
    """
    این تابع روی تصویر اصلی:
      - دور هر شی یک bounding box رنگی می‌کشد (سبز برای نرمال، قرمز برای معیوب)
      - شماره هر شی را داخل/کنار باکس می‌نویسد
      - یک پنل آماری در گوشه بالا-سمت‌چپ تصویر رسم می‌کند
    """
    # کپی گرفتن از تصویر اصلی تا تصویر ورودی دستکاری نشود
    output = img.copy()

    # شمارنده‌های آماری
    total_count = len(objects_info)
    normal_count = sum(1 for obj in objects_info if obj["status"] == "normal")
    defective_count = total_count - normal_count

    # حلقه روی تمام اشیاء برای رسم باکس و شماره
    for idx, obj in enumerate(objects_info, start=1):
        x, y, w, h = obj["bbox"]

        # انتخاب رنگ بر اساس وضعیت شی: سبز=نرمال، قرمز=معیوب
        if obj["status"] == "normal":
            color = (0, 255, 0)   # سبز (BGR)
        else:
            color = (0, 0, 255)   # قرمز (BGR)

        # رسم مستطیل دور شی با ضخامت خط 2
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

        # نوشتن شماره شی بالای مستطیل
        cv2.putText(output, str(idx), (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ---------------------------------------------------------------
    # رسم پنل آماری در گوشه بالا-سمت‌چپ تصویر
    # ---------------------------------------------------------------
    panel_w, panel_h = 220, 90   # ابعاد پنل آماری

    # رسم یک مستطیل نیمه‌شفاف به‌عنوان پس‌زمینه پنل
    overlay = output.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (50, 50, 50), -1)
    # ترکیب overlay با تصویر اصلی برای ایجاد حالت نیمه‌شفاف (alpha blending)
    cv2.addWeighted(overlay, 0.6, output, 0.4, 0, output)

    # نوشتن متن‌های آماری روی پنل
    cv2.putText(output, f"Total: {total_count}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(output, f"Normal: {normal_count}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(output, f"Defective: {defective_count}", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # برگرداندن تصویر نهایی
    return output


def save_csv_report(objects_info, csv_path):
    """
    این تابع اطلاعات هر شی را در یک فایل CSV ذخیره می‌کند.
    ستون‌ها: شماره، مساحت، x مرکز، y مرکز، وضعیت
    """
    # باز کردن فایل CSV برای نوشتن (با encoding مناسب برای فارسی)
    with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as csv_file:
        # تعریف writer برای نوشتن سطرها
        writer = csv.writer(csv_file)

        # نوشتن سطر هدر (عنوان ستون‌ها)
        writer.writerow(["ID", "Area(px)", "Center_X", "Center_Y", "Status"])

        # نوشتن اطلاعات هر شی در یک سطر جدید
        for idx, obj in enumerate(objects_info, start=1):
            cx, cy = obj["center"]
            writer.writerow([idx, obj["area"], cx, cy, obj["status"]])


def main():
    """
    تابع اصلی برنامه: تمام مراحل را به ترتیب اجرا می‌کند.
    """
    # مرحله 1: خواندن تصویر ورودی
    img = load_image(INPUT_IMAGE_PATH)

    # مرحله 2: پیش‌پردازش تصویر و تولید ماسک باینری
    mask = preprocess_image(img)

    # مرحله 3: پیدا کردن اشیاء با Connected Components
    objects_info = find_objects_with_connected_components(mask)

    # مرحله 4: دسته‌بندی اشیاء به نرمال/معیوب بر اساس مساحت
    objects_info, mean_area = classify_objects(objects_info)

    # چاپ اطلاعات کلی در کنسول
    print(f"تعداد کل اشیاء شناسایی‌شده: {len(objects_info)}")
    print(f"میانگین مساحت اشیاء: {mean_area:.2f} پیکسل")

    # مرحله 5: رسم نتایج روی تصویر (باکس‌ها، شماره‌ها، پنل آماری)
    result_img = draw_results(img, objects_info)

    # مرحله 6: ذخیره تصویر نهایی روی دیسک
    cv2.imwrite(OUTPUT_IMAGE_PATH, result_img)
    print(f"تصویر نتیجه در '{OUTPUT_IMAGE_PATH}' ذخیره شد.")

    # مرحله 7: ذخیره گزارش CSV
    save_csv_report(objects_info, OUTPUT_CSV_PATH)
    print(f"گزارش CSV در '{OUTPUT_CSV_PATH}' ذخیره شد.")

    # مرحله 8: نمایش تصویر نتیجه در یک پنجره (اختیاری)
    cv2.imshow("Result", result_img)   # نمایش تصویر خروجی
    cv2.imshow("Mask", mask)            # نمایش ماسک باینری برای بررسی
    cv2.waitKey(0)                       # منتظر ماندن تا کاربر کلیدی بزند
    cv2.destroyAllWindows()              # بستن تمام پنجره‌ها


# ---------------------------------------------------------------
# نقطه شروع اجرای برنامه
# ---------------------------------------------------------------
if __name__ == "__main__":
    # اجرای تابع اصلی فقط زمانی که فایل به‌صورت مستقیم اجرا شود
    main()
