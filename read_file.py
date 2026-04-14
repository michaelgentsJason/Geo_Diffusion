import numpy as np
import h5py
import os
import operator
import re
import matplotlib.pyplot as plt
from scipy import io


def read_h(k_gen):
    k = k_gen
    os.chdir('MODFLOW_model')
    k_file = 'K.dat'
    os.remove(k_file)
    h_file = 'th.hed'
    if os.path.exists(h_file):
        os.remove(h_file)

    np.savetxt(k_file, np.exp(k))

    # 运行modflow
    os.system('mf2k trueh.nam')

    # 读取观测结果
    h = np.loadtxt(h_file)

    return h.reshape((5, 64, 64))
