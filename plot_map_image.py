from PIL import Image                    # Pillow để xử lý ảnh
import matplotlib.pyplot as plt
import pandas as pd

# df = pd.read_csv('EKF_Data_6.csv')

# x = df["x"]
# y = df["y"]

# -------- 1. Đọc & resize --------------------------------------------------
img_path  = "Track.png"           # tệp gốc
img       = Image.open(img_path)

# Nếu muốn giữ nguyên tỉ lệ nhưng chèn viền (letter-box) thì   img.thumbnail((400, 400))
# Dưới đây là resize ép đúng 400×400:
# img = img.transpose(Image.FLIP_LEFT_RIGHT)
img = img.transpose(Image.FLIP_TOP_BOTTOM)
img_resized = img.resize((500, 400), Image.LANCZOS)   # hoặc Image.BILINEAR

# -------- 2. Tạo figure 400×400 px ----------------------------------------
dpi = 100                                             # 100 px / inch
fig = plt.figure(figsize=(4, 4), dpi=dpi)
ax  = fig.add_subplot(111)

# -------- 3. Hiển thị ảnh --------------------------------------------------
ax.imshow(img_resized, origin='lower')
ax.axis('off')                                        # ẩn khung & ticks
# ax.scatter(x, y)
plt.tight_layout(pad=0)                               # bỏ viền trắng
plt.show()
