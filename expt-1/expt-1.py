import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

np.random.seed(42)
data=np.random.randint(10,100, size=(10,2))
print(f"data:\n {data}")

mm= MinMaxScaler()
mmdata = mm.fit_transform(data)
print(f"mmdata:\n {mmdata}")

std= StandardScaler()
stddata = std.fit_transform(data)
print(f"stddata:\n {stddata}")

nm = Normalizer(norm='l2')
nmdata = nm.fit_transform(data)
print(f"nmdata:\n {nmdata}")


def graph(m, n, title, datas):
    axes[m,n].plot(datas[:,0], marker="o", label="feature 1", color="green")
    axes[m,n].plot(datas[:,1], marker="s", label="feature 2", color="red")
    axes[m,n].set_title(title)
    axes[m,n].legend()
    axes[m,n].grid()

fig, axes = plt.subplots(2,2,figsize=(10,10))

graph(0,0, "original data", data)
graph(0,1, "MinMax", mmdata)
graph(1,0, "Std", stddata)
graph(1,1, "Norm", nmdata)


plt.tight_layout()
plt.show()