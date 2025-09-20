import pandas as pd
import numpy as np

std = []

for i in range(1, 9):
    df = pd.read_csv(f'./point{i}.csv')

    sigma_x = np.std(df["x"], ddof=1)
    sigma_y = np.std(df["y"], ddof=1)
    std.append([sigma_x, sigma_y])
    print(sigma_x, sigma_y)

std = np.array(std)

var_ = std**2                       # phương sai
R_mean  = np.diag(var_.mean(axis=0))
R_median= np.diag(np.median(var_,axis=0))
R_95pct = np.diag(np.percentile(var_,95,axis=0))

print(R_mean)
print(R_median)
print(R_95pct)