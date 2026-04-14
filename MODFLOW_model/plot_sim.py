# import torch
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy import io


# h_initial = np.ones((64, 64)) * 200
# h_initial[:, 0] = 205
# np.savetxt('IH.DAT', h_initial)

os.system('mf2k trueh.nam')

k = np.loadtxt('K.dat')
mm=plt.imshow(np.log(k), origin='lower', cmap='coolwarm')
plt.xlabel('$x$')
plt.ylabel('$y$')
plt.title("kreal")
plt.colorbar(mm,fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()

trueh = np.loadtxt('./th.hed')
trueh = trueh.reshape((5, 64, 64))
for i in [0, 1, 2, 3, 4]:
    mm=plt.imshow(trueh[i], origin='lower', cmap='coolwarm')
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title("h$(x,y)$")
    # plt.xlim(0,51)
    # plt.ylim(0,51)
    plt.colorbar(mm,fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()
