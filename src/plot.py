import matplotlib.pyplot as plt
import numpy as np


def plot_trajectories(x, y, Tobs=8, Tp=12):
    seqx, seqy = x[0].numpy(), y[0].numpy()
    maskx, masky = x[1].numpy(), y[1].numpy()

    print(seqx.shape, maskx.shape, seqy.shape, masky.shape)

    for i in range(seqx.shape[0]):
        plt.plot(seqx[i, maskx[i, :Tobs], 0], seqx[i, maskx[i, :Tobs], 1], 'bo', markersize=2)
        plt.plot(seqy[i, masky[i, :Tp], 0], seqy[i, masky[i, :Tp], 1], 'ro', markersize=2)
    plt.show()


def plot_random_trajectorries(dataset, split, fold, num=5):
    view = dataset.view(split, fold)
    indices = np.random.choice(len(view), size=num, replace=False)
    for idx in indices:
        plot_trajectories(*view[idx])
