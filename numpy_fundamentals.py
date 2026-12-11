import urllib.request
import numpy as np

arr_1d = np.array([10, 20, 30, 40])
arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
arr_3d = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

print("1D:", arr_1d.shape, arr_1d.ndim)
print("2D:", arr_2d.shape, arr_2d.ndim)
print("3D:", arr_3d.shape, arr_3d.ndim)

bias = np.array([10, 20, 30])
print("Broadcasted:\n", arr_2d + bias)
print("Vectorised * 2:", arr_1d * 2)

a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
print("Matrix mul:\n", a @ b)

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
csv_path = "iris.csv"
urllib.request.urlretrieve(url, csv_path)

data = np.genfromtxt(csv_path, delimiter=",", skip_header=1, usecols=(0, 1, 2, 3))
sepal_length = data[:, 0]
petal_length = data[:, 2]

print("Dataset shape:", data.shape)
print("Mean (sepal_length, petal_length):", np.nanmean(sepal_length), np.nanmean(petal_length))
print("Std  (sepal_length, petal_length):", np.nanstd(sepal_length), np.nanstd(petal_length))
print("Correlation matrix:\n", np.corrcoef(sepal_length, petal_length))
