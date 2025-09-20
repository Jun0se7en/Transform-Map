import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Thư viện hỗ trợ đồ họa 3D trong matplotlib
import pandas as pd
from scipy.spatial.transform import Rotation as R
from PIL import Image

def procrustes_transform(P, Q):
    # P, Q shape = (N,2)
    # Center data
    P_centered = P - P.mean(axis=0)
    Q_centered = Q - Q.mean(axis=0)

    # SVD
    U, _, Vt = np.linalg.svd(P_centered.T @ Q_centered)
    R = U @ Vt

    # Scale
    scale = np.trace(Q_centered.T @ P_centered @ R) / np.trace(P_centered.T @ P_centered)

    # R_fix = np.eye(2)

    # Translation
    t = Q.mean(axis=0) - scale * (R @ P.mean(axis=0))

    return scale, R, t

# Ánh xạ điểm mới p:
def map_point(p, scale, R, t):
    return scale * (p @ R.T) + t

if __name__ == "__main__":

    real_anchor = []
        
    # Load the CSV file
    for i in range(1, 18):
        df = pd.read_csv(f'./points/point{i}.csv')
        real_anchor.append((np.mean(df['x']), np.mean(df['y']), np.mean(df['z'])))

    real_anchor = np.array(real_anchor, dtype=float)

    # print(real_anchor)

    rotation_degrees = 12 # Origin: 152
    rotation_radians = np.radians(rotation_degrees)
    rotation_axis = np.array([1, 0, 0])

    rotation_vector = rotation_radians * rotation_axis
    rotation_x = R.from_rotvec(rotation_vector)

    rotation_anchor = rotation_x.apply(real_anchor)

    ### Rotation and Scaling ###
    rotation_degrees = -5 # Origin: 152
    rotation_radians = np.radians(rotation_degrees)
    rotation_axis = np.array([0, 1, 0])

    rotation_vector = rotation_radians * rotation_axis
    rotation = R.from_rotvec(rotation_vector)

    rotation_anchor = rotation.apply(rotation_anchor)

    x = rotation_anchor[:, 0]  # Trục x
    y = rotation_anchor[:, 1]  # Trục y
    z = rotation_anchor[:, 2]  # Trục z

    # Tạo colormap có 11 màu
    cmap = plt.get_cmap('tab20')  # colormap có nhiều màu phân biệt tốt
    colors = [cmap(i) for i in np.linspace(0, 1, 20)]

    # Tạo figure và trục 3D
    fig = plt.figure(figsize=(12, 5))
    # ax1 = fig.add_subplot(1, 2, 1, projection='3d')

    # # Vẽ từng điểm với màu riêng và gán label
    # for i in range(real_anchor.shape[0]):
    #     ax1.scatter(x[i], y[i], z[i], color=colors[i], label=f'Point {i+1}', s=50)

    # # Đặt tên trục (tuỳ chọn)
    # ax1.set_xlabel('X')
    # ax1.set_ylabel('Y')
    # ax1.set_zlabel('Z')
    # ax1.grid(True)
    # ax1.legend()

    # Plot 2D ở subplot 2
    ax2 = fig.add_subplot(1, 2, 2)
    for i in range(real_anchor.shape[0]):
        ax2.scatter(x[i], y[i], color=colors[i], label=f'Point {i+1}', s=50)
    ax2.set_title('2D Plot')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.grid(True)
    ax2.legend()
    
    # map_anchor = [(61, 1115), (627,722), (720, 552), (550, 458), (456, 628), (1118, 64), (456, 1078), (456, 176)]
    # map_anchor = [(21, 380), (212, 244), (244, 185), (186, 154), (154, 212), (378, 20), (154, 365), (154, 59)]
    map_anchor = [(413, 312), (383, 338), (362, 302), (392, 277), (369, 132), (370, 42), (356, 27), (114, 36), (47, 10), (82, 116), (136, 116), (181, 116), (198, 26), (8, 132), (48, 189), (123, 215), (7, 305)]
    map_anchor = np.array(map_anchor, dtype=float)  # (N,2)
    rotation_anchor = rotation_anchor[:, :2]  # Chỉ lấy 2D (bỏ z)
    rotation_anchor = np.array(rotation_anchor, dtype=float)  # (N,2)

    # x_transformed_anchor = rotation_anchor[:, 0]
    # y_transformed_anchor = rotation_anchor[:, 1]

    ax3 = fig.add_subplot(1, 2, 1)
    
    # Áp dụng:
    scale, R, t = procrustes_transform(rotation_anchor, map_anchor)
    
    df = pd.read_csv('./data/data1.csv')
    # df = pd.read_csv('./Filtered_Data9.csv')
    data = df[['x', 'y', 'z']].values
    
    transformed_anchor = map_point(rotation_anchor, scale, R, t)  # Chỉ lấy 2D (bỏ z)
    
    rotation_points = rotation_x.apply(data)

    rotation_points = rotation.apply(rotation_points)  # Chuyển đổi dữ liệu gốc theo ma trận xoay

    # print(rotation_points)
    rotation_points = rotation_points[:, :2]  # Chỉ lấy 2D (bỏ z)
    transformed_points = map_point(rotation_points, scale, R, t)  # Chỉ lấy 2D (bỏ z)
    transformed_points[:, 1] = transformed_points[:, 1]
    print(transformed_points)
    x_transformed_anchor = transformed_anchor[:, 0]  # Trục x
    y_transformed_anchor = transformed_anchor[:, 1]  # Trục y

    y_transformed_anchor = y_transformed_anchor
    
    # Load the image
    image = Image.open('./Track.png')
    image = image.transpose(Image.FLIP_TOP_BOTTOM)
    # image = image.transpose(Image.FLIP_LEFT_RIGHT)
    img_resized = image.resize((500, 400), Image.LANCZOS)
    ax3.imshow(img_resized, origin='lower')  # Giả sử kích thước bản đồ là 1200x1200 px
    x_map_anchor = map_anchor[:, 0]  # Chỉ lấy 2D (bỏ z)
    y_map_anchor = map_anchor[:, 1]  # Chỉ lấy trục y
    for i in range(rotation_anchor.shape[0]):
        ax3.scatter(x_transformed_anchor[i], y_transformed_anchor[i], color=colors[i], label=f'TPoint {i+1}')
        # ax3.scatter(x_map_anchor[i], y_map_anchor[i], color=colors[i+8], label=f'MPoint {i+1}')
    
    # ax3.scatter(transformed_points[0][0], transformed_points[0][1], color='red', label='Begin', s=50)
    # ax3.scatter(transformed_points[1:, 0], transformed_points[1:, 1], color='blue', label='Transformed Points', s=10)
    # ax3.scatter(transformed_points[-1][0], transformed_points[-1][1], color='yellow', label='End', s=50)
    ax3.set_title('Map with Anchors')
    ax3.set_xlabel('X Coordinate')
    ax3.set_ylabel('Y Coordinate')

    # Hiển thị plot
    plt.tight_layout()
    plt.show()
