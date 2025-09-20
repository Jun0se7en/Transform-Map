import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
import pandas as pd
from sklearn.decomposition import PCA

import random, numpy as np
def ransac_similarity(A, B, thresh=15, iters=500):
    best_inlier, best_params = 0, None
    N = len(A)
    for _ in range(iters):
        idx = random.sample(range(N), 3)
        s, _, R, t = fit_similarity(A[idx], B[idx])
        B_est = (s*(R@A.T).T)+t
        err   = np.linalg.norm(B - B_est, axis=1)
        inlier = (err < thresh).sum()
        if inlier > best_inlier:
            best_inlier, best_params = inlier, (s,R,t)
    return best_params

def fit_similarity(src_xy, dst_uv, allow_scaling=True):
    """
    Ước lượng s, R, t sao cho dst ≈ s·R·src + t
    Trả về:  s (scalar)        – hệ số tỉ lệ
             theta_rad (float) – góc xoay (rad)
             R (2×2)           – ma trận xoay
             t (1×2)           – tịnh tiến
    """
    A = np.asarray(src_xy, float)
    B = np.asarray(dst_uv, float)
    assert A.shape == B.shape and A.shape[0] >= 2

    # 1) bỏ tâm
    cA, cB = A.mean(0), B.mean(0)
    A0, B0 = A - cA, B - cB

    # 2) ma trận hiệp phương sai & SVD
    H = A0.T @ B0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:          # tránh phản chiếu
        Vt[1] *= -1
        R = Vt.T @ U.T

    # 3) tỉ lệ
    if allow_scaling:
        s = np.sqrt((B0**2).sum() / (A0**2).sum())
    else:
        s = 1.0

    # 4) tịnh tiến
    t = cB - s * (R @ cA)

    # 5) góc
    theta = np.arctan2(R[1, 0], R[0, 0])
    return s, theta, R, t

def transform_points(points_xy, s, R, t):
    """Biến đổi mảng (M,2) từ mét → pixel."""
    P = np.asarray(points_xy, float)
    return (s * (R @ P.T).T) + t

if __name__ == "__main__":
    
    map_anchor = [(61, 1115), (627,722), (720, 552), (550, 458), (456, 628), (1118, 64), (456, 1078), (456, 176)]
    
    real_anchor = []
    
    # Load the CSV file
    for i in range(1, 9):
        df = pd.read_csv(f'./points/point{i}.csv')
        real_anchor.append((np.mean(df['x']), np.mean(df['y'])))
    
    map_anchor = np.array(map_anchor, dtype=float)  # (N,2)
    real_anchor = np.array(real_anchor, dtype=float)  # (N,2)
    
    # Lấy chỉ 2 trục x, y (bỏ z)
    xy = real_anchor[:, :2]  # hoặc np.column_stack((points[:,0], points[:,1]))

    # Áp PCA để tìm hướng chính
    pca = PCA(n_components=2)
    pca.fit(xy)

    # Vector chính (first principal component)
    v = pca.components_[0]  # vector 2D

    # Góc alpha giữa vector v và trục x (1,0)
    alpha = np.arctan2(v[1], v[0])  # radians

    print(f"Góc xoay α = {np.degrees(alpha):.2f} độ")

    # Tạo ma trận xoay ngược lại góc -α để “đảo ngược xoay”
    c, s = np.cos(-alpha), np.sin(-alpha)
    R_inv = np.array([[c, -s],
                    [s,  c]])

    # Xoay lại các điểm xy
    xy_corrected = xy @ R_inv.T
    
    real_anchor = xy_corrected
    print("Các điểm sau khi xoay ngược:", real_anchor)
        
    # 1) Đưa 10 anchor vào
    s, theta, R, t = fit_similarity(real_anchor, map_anchor)
    # Sai số từng cặp
    pred = (s * (R @ real_anchor.T).T) + t           # (N,2)
    err  = np.linalg.norm(pred - map_anchor, axis=1)

    for i,(e,p_est,p_true) in enumerate(zip(err, pred, map_anchor), start=1):
        print(f"{i:2d}:  error = {e:7.2f}px    est = {p_est}   true = {p_true}")

    print("RMSE =", np.sqrt((err**2).mean()), "px")
    print("Tỉ lệ:", s, "px/m")
    print("Góc xoay:", np.degrees(theta), "deg")
    print("Tịnh tiến (px):", t)

    # 2) Chuyển mọi điểm thực mới
    transformed_anchor = np.vstack([transform_points(p, s, R, t) for p in real_anchor])
    
    # Load the image
    image = plt.imread('./BFMC2025_Map.png')
    # Display the original and filtered images
    plt.figure(figsize=(10, 5))
    plt.title("Original Image") 
    plt.imshow(image)
    
    plt.scatter([x[0] for x in transformed_anchor], [y[1] for y in transformed_anchor], color='red', label='Transformed Real Anchor Points')
    plt.scatter([x[0] for x in map_anchor], [y[1] for y in map_anchor], color='blue', label='Map Anchor Points')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    # plt.legend()
    plt.show()