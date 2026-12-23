"""Convert the Kaggle training output (<tag>.weights.h5, TensorFlow 2.20+/tf_keras) into a full Keras-2 HDF5 model
that loads with hsenet_tf.load_any in TensorFlow 2.15, and check that both give identical outputs.

usage: python tools/weights_to_h5.py runs/HSENet/HSENet.weights.h5 weights/HSENet.h5
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import hsenet_tf as H  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
m = H.build_hsenet((128, 128, 3), use_swin=False, name='HSENet')
m.load_weights(src)
print('parameters:', m.count_params())
m.save(out)
m2 = H.load_any(out)
x = np.random.rand(1, 128, 128, 3).astype('float32')
print('max difference after reload:', float(np.abs(m(x).numpy() - m2(x).numpy()).max()))
