import numpy as np
import h5py
import random
import matplotlib.pyplot as plt


def load_data(ntrain):

    fname = 'dataset_train.h5'
    hf = h5py.File(fname, 'r')
    k = hf['k_train'][:ntrain]
    h = hf['h_train'][:ntrain]
    hf.close()
    x = np.concatenate((k, h), 1)

    return x