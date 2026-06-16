import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150, sharex=True, sharey=True)
sc = axes[2].scatter(np.random.rand(10), np.random.rand(10), c=np.random.rand(10))

plt.colorbar(sc, ax=axes.ravel().tolist(), label="Test")
plt.tight_layout()
fig.savefig('test_plot1.png')

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150, sharex=True, sharey=True, layout="constrained")
sc = axes[2].scatter(np.random.rand(10), np.random.rand(10), c=np.random.rand(10))
fig.colorbar(sc, ax=axes.ravel().tolist(), label="Test")
fig.savefig('test_plot2.png')

