"""
hsenet_tf.py  --  HSENet model definition, losses and loaders (TensorFlow / Keras 2.x)

The building blocks below are copied UNCHANGED from New_ConeNet_v7.ipynb, CELL 4 (the cell
that trained DN_model/ConeNet_v8.keras, the model behind every number in the paper).

FINDING (reviewer point 4): in that cell `SwinTransformerBlock` had NO call() method, so in
ConeNet_v8 the eight "Swin" blocks were identity layers with zero parameters (ConeNet_v8 =
11,568,215 params = this architecture with use_swin=False).

`SwinBlock` below is a working Swin Transformer block (windowed + shifted-window multi-head
self-attention with relative position bias, LayerNorm, GELU MLP, residuals), placed exactly where the
paper says: after SE in every encoder stage and after the conv block in every decoder stage.
build_hsenet() default = paper architecture with Swin = 14,548,375 parameters
(window 8, 8 heads, MLP ratio 4; consecutive blocks alternate W-MSA / SW-MSA).
"""
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.initializers import lecun_normal
from tensorflow.keras.layers import (Activation, Add, BatchNormalization, Concatenate, Conv2D, Dense,
                                     Dropout, GlobalAveragePooling2D, Input, Lambda, LayerNormalization,
                                     MaxPooling2D, Multiply, Reshape, Subtract, UpSampling2D)
from tensorflow.keras.models import Model


# =============================================================================
# Blocks -- verbatim from New_ConeNet_v7.ipynb CELL 4
# =============================================================================
def se_block(input_tensor, ratio=16):
    filters = input_tensor.shape[-1]
    se = GlobalAveragePooling2D()(input_tensor)
    se = Reshape((1, 1, filters))(se)
    se = Dense(max(1, filters // ratio), activation='relu', kernel_initializer=lecun_normal(), use_bias=False)(se)
    se = Dense(filters, activation='sigmoid', kernel_initializer=lecun_normal(), use_bias=False)(se)
    return Multiply()([input_tensor, se])


def attention_se_block(x, g, inter_channel, use_se=True):
    # NOTE for the paper: output = sigmoid(psi) * SE(x).  There is NO "(1-m)*h" term.
    if use_se:
        x = se_block(x)
    theta_x = Conv2D(inter_channel, 1, padding='same', kernel_initializer=lecun_normal())(x)
    phi_g = Conv2D(inter_channel, 1, padding='same', kernel_initializer=lecun_normal())(g)
    add_xg = Add()([theta_x, phi_g])
    act_xg = Activation('relu')(add_xg)
    psi = Conv2D(1, 1, padding='same', kernel_initializer=lecun_normal())(act_xg)
    sigmoid_xg = Activation('sigmoid')(psi)
    return Multiply()([sigmoid_xg, x])


def self_attention_se_block(inputs, use_se=True):
    if use_se:
        inputs = se_block(inputs)
    channels = K.int_shape(inputs)[-1]
    reduced = max(1, channels // 8)
    f = Conv2D(reduced, 1, padding='same', kernel_initializer=lecun_normal())(inputs)   # key
    g = Conv2D(reduced, 1, padding='same', kernel_initializer=lecun_normal())(inputs)   # query
    h = Conv2D(channels, 1, padding='same', kernel_initializer=lecun_normal())(inputs)  # value
    f_flat = Reshape((-1, reduced))(f)
    g_flat = Reshape((-1, reduced))(g)
    h_flat = Reshape((-1, channels))(h)
    s = Lambda(lambda x: tf.matmul(x[0], x[1], transpose_b=True))([g_flat, f_flat])
    beta = Activation('softmax')(s)
    o = Lambda(lambda x: tf.matmul(x[0], x[1]))([beta, h_flat])
    o = Reshape(K.int_shape(inputs)[1:])(o)
    return Add()([o, inputs])


def multi_scale_block(inputs, filters):
    c3 = Conv2D(filters, 3, padding='same', activation='relu', kernel_initializer=lecun_normal())(inputs)
    c5 = Conv2D(filters, 5, padding='same', activation='relu', kernel_initializer=lecun_normal())(inputs)
    return Concatenate()([c3, c5])


def single_scale_block(inputs, filters):
    """Ablation only: one 3x3 branch with the same output width (2*filters)."""
    return Conv2D(2 * filters, 3, padding='same', activation='relu', kernel_initializer=lecun_normal())(inputs)


def conv_block(inputs, filters, kernel_size=3, padding='same', multiscale=True):
    x = multi_scale_block(inputs, filters) if multiscale else single_scale_block(inputs, filters)
    shortcut = inputs
    if inputs.shape[-1] != filters * 2:
        shortcut = Conv2D(filters * 2, 1, padding='same', kernel_initializer=lecun_normal())(inputs)
    x = Conv2D(filters * 2, kernel_size, padding=padding, kernel_initializer=lecun_normal())(x)
    x = Add()([x, shortcut])
    return Activation('relu')(x)


def compute_pyramid_filters(num_blocks, initial_filters, increment):
    return [initial_filters + i * increment for i in range(num_blocks)]


# =============================================================================
# Swin Transformer block (Liu et al., ICCV 2021) -- a WORKING implementation
# =============================================================================
def window_index_and_mask(H, W, ws, shift):
    """Static helpers computed once in numpy:
    rel_index (N, N): index into the (2ws-1)^2 relative-position-bias table,
    mask (nW, N, N) or None: -100 between tokens that came from different regions after the cyclic shift."""
    import numpy as np
    coords = np.stack(np.meshgrid(np.arange(ws), np.arange(ws), indexing='ij')).reshape(2, -1)   # 2, N
    rel = coords[:, :, None] - coords[:, None, :]                                                 # 2, N, N
    rel = rel.transpose(1, 2, 0) + (ws - 1)
    rel_index = (rel[..., 0] * (2 * ws - 1) + rel[..., 1]).astype('int32')
    if shift == 0:
        return rel_index, None
    img = np.zeros((H, W), 'float32')
    cnt = 0
    for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
        for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
            img[hs, wsl] = cnt
            cnt += 1
    win = img.reshape(H // ws, ws, W // ws, ws).transpose(0, 2, 1, 3).reshape(-1, ws * ws)       # nW, N
    mask = win[:, None, :] - win[:, :, None]
    mask = np.where(mask != 0, -100.0, 0.0).astype('float32')
    return rel_index, mask


import os as _os
# Where the Swin blocks compute. tensorflow-metal (Apple GPU) mis-compiles this graph when the same ops appear
# at several feature-map sizes (wrong gradients / crashed slices; see 10_ and 11_ scripts), so by default the
# Swin blocks run on the CPU while the rest of HSENet stays on the GPU. Set HSENET_SWIN_DEVICE=gpu to override.
SWIN_DEVICE = _os.environ.get('HSENET_SWIN_DEVICE', 'cpu').lower()


class SwinBlock(tf.keras.layers.Layer):
    """One Swin Transformer block, applied at the channel width it receives (no projections):
        x = x + W-MSA/SW-MSA(LN(x))          windowed multi-head self-attention + relative position bias
        x = x + MLP(LN(x))                   Linear(C->4C) -> GELU -> Linear(4C->C)
    shift_size = 0 -> regular windows (W-MSA); shift_size = window_size//2 -> shifted windows (SW-MSA).
    window_size must divide the feature-map size (8 divides 128/64/32/16; the paper's 7 does not)."""

    def __init__(self, num_heads=8, window_size=8, shift_size=0, mlp_ratio=4.0, **kwargs):
        super().__init__(**kwargs)
        self.num_heads, self.window_size, self.shift_size, self.mlp_ratio = num_heads, window_size, shift_size, mlp_ratio

    def build(self, input_shape):
        H, W, C = int(input_shape[1]), int(input_shape[2]), int(input_shape[3])
        ws = min(self.window_size, H, W)
        shift = self.shift_size if min(H, W) > ws else 0
        assert H % ws == 0 and W % ws == 0, f'window {ws} must divide feature map {H}x{W}'
        assert C % self.num_heads == 0, f'channels {C} not divisible by heads {self.num_heads}'
        self.H, self.W, self.C, self.ws, self.shift = H, W, C, ws, shift
        self.N, self.nW, self.hd = ws * ws, (H // ws) * (W // ws), C // self.num_heads
        self.norm1 = LayerNormalization(epsilon=1e-5)
        self.qkv = Dense(3 * C)
        # zero-initialised output layers: each Swin block starts as an identity mapping, so training
        # begins from the plain CNN and the attention branch is learned gradually (stabilises training)
        self.proj = Dense(C, kernel_initializer='zeros')
        self.norm2 = LayerNormalization(epsilon=1e-5)
        self.fc1 = Dense(int(C * self.mlp_ratio), activation='gelu')
        self.fc2 = Dense(C, kernel_initializer='zeros')
        self.rel_table = self.add_weight(name='relative_position_bias_table',
                                         shape=((2 * ws - 1) ** 2, self.num_heads),
                                         initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
                                         trainable=True)
        idx, mask = window_index_and_mask(H, W, ws, shift)
        # one-hot (N*N, table_rows) so the bias lookup is a dense matmul: tf.gather on a variable gives a
        # sparse (IndexedSlices) gradient whose Adam update has no Apple-GPU (Metal) kernel
        import numpy as np
        T = (2 * ws - 1) ** 2
        self.rel_onehot = tf.constant(np.eye(T, dtype='float32')[idx.reshape(-1)])
        self.attn_mask = None if mask is None else tf.constant(mask)
        super().build(input_shape)

    # NOTE: every tensor below has at most 4 dimensions. The first version used 5-D/6-D reshapes and
    # transposes; on the Apple-GPU (tensorflow-metal) plugin their GRADIENTS were wrong (forward was fine),
    # which made the Swin model train badly (diagnosed with 10_diagnose_swin.py). Same maths, 4-D only.
    def _partition(self, x):            # (B,H,W,C) -> (B*nW, N, C)
        ws = self.ws
        x = tf.reshape(x, [-1, ws, self.W // ws, ws * self.C])     # (B*H/ws, ws, W/ws, ws*C)
        x = tf.transpose(x, [0, 2, 1, 3])                           # (B*H/ws, W/ws, ws, ws*C)
        return tf.reshape(x, [-1, self.N, self.C])

    def _reverse(self, w):              # (B*nW, N, C) -> (B,H,W,C)
        ws = self.ws
        x = tf.reshape(w, [-1, self.W // ws, ws, ws * self.C])     # (B*H/ws, W/ws, ws, ws*C)
        x = tf.transpose(x, [0, 2, 1, 3])                           # (B*H/ws, ws, W/ws, ws*C)
        return tf.reshape(x, [-1, self.H, self.W, self.C])

    @staticmethod
    def _shift(x, s):                   # cyclic shift by s pixels on H and W (= tf.roll), via slicing
        sh, sw = s % x.shape[1], s % x.shape[2]
        if sh:
            x = tf.concat([x[:, -sh:], x[:, :-sh]], axis=1)
        if sw:
            x = tf.concat([x[:, :, -sw:], x[:, :, :-sw]], axis=2)
        return x

    def _heads(self, t):                # (B*nW, N, C) -> (B*nW, heads, N, hd)
        return tf.transpose(tf.reshape(t, [-1, self.N, self.num_heads, self.hd]), [0, 2, 1, 3])

    def call(self, x):
        if SWIN_DEVICE != 'cpu':
            return self._call(x)

        # Forward AND backward pinned to the CPU. A plain tf.device() scope only pins the forward pass;
        # TensorFlow may still place the gradient ops on the Apple GPU, where tensorflow-metal mis-compiles them.
        # The custom gradient recomputes the block on the CPU and differentiates it there.
        @tf.custom_gradient
        def _cpu_block(x_in):
            with tf.device('/CPU:0'):
                y = self._call(x_in)

            def grad(dy, variables=None):
                vs = list(variables) if variables is not None else []
                with tf.device('/CPU:0'):
                    with tf.GradientTape() as tape:
                        tape.watch(x_in)
                        for v in vs:
                            tape.watch(v)
                        y2 = self._call(x_in)
                    g = tape.gradient(y2, [x_in] + vs, output_gradients=tf.identity(dy))
                g = [tf.zeros_like(t) if gi is None else gi for gi, t in zip(g, [x_in] + vs)]
                return g[0], g[1:]

            return y, grad

        return _cpu_block(x)

    def _call(self, x):
        shortcut = x
        h = self.norm1(x)
        if self.shift:
            h = self._shift(h, -self.shift)
        w = self._partition(h)                                                       # B*nW, N, C
        qkv = self.qkv(w)                                                            # B*nW, N, 3C
        C = self.C
        q = self._heads(qkv[:, :, :C]) * (self.hd ** -0.5)
        k = self._heads(qkv[:, :, C:2 * C])
        v = self._heads(qkv[:, :, 2 * C:])
        attn = tf.matmul(q, k, transpose_b=True)                                     # B*nW, heads, N, N
        bias = tf.reshape(tf.matmul(self.rel_onehot, self.rel_table), [self.N, self.N, self.num_heads])
        attn = attn + tf.transpose(bias, [2, 0, 1])[None]
        if self.attn_mask is not None:
            attn = attn + tf.tile(self.attn_mask[:, None], [tf.shape(x)[0], 1, 1, 1])  # (B*nW,1,N,N)
        attn = tf.nn.softmax(attn, axis=-1)
        o = tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3])                           # B*nW, N, heads, hd
        o = self.proj(tf.reshape(o, [-1, self.N, C]))
        o = self._reverse(o)
        if self.shift:
            o = self._shift(o, self.shift)
        x = shortcut + o
        return x + self.fc2(self.fc1(self.norm2(x)))

    def get_config(self):
        c = super().get_config()
        c.update(num_heads=self.num_heads, window_size=self.window_size, shift_size=self.shift_size,
                 mlp_ratio=self.mlp_ratio)
        return c


# =============================================================================
# Model
# =============================================================================
def build_hsenet(input_shape=(128, 128, 3), use_se=True, use_att_gate=True,
                 use_bottleneck_sa=True, multiscale=True, use_swin=True,
                 swin_heads=8, swin_window=8, swin_shift=True, name='HSENet'):
    """HSENet as described in the paper (Fig. 4): every encoder stage = multi-scale residual conv block
    -> SE -> Swin block; bottleneck = conv block -> Self-Attention-SE; every decoder stage = upsample ->
    Attention-SE gate on the skip -> concat -> conv block -> Swin block. Consecutive Swin blocks alternate
    regular (W-MSA) and shifted (SW-MSA) windows, as in Swin.
    use_swin=False reproduces ConeNet_v8 exactly (11,568,215 parameters).

    Ablation switches (each removes ONE component, everything else unchanged):
      use_swin=False          : no Swin blocks (= the old ConeNet_v8)
      use_se=False            : no SE in encoder, skip gates or bottleneck
      use_att_gate=False      : decoder concatenates skip features directly (no attention gate)
      use_bottleneck_sa=False : bottleneck has no self-attention (SE only, if use_se)
      multiscale=False        : 3x3 branch only instead of parallel 3x3 + 5x5
    """
    inputs = Input(input_shape)
    fl = compute_pyramid_filters(5, 32, 32)               # [32, 64, 96, 128, 160]
    n_swin = [0]

    def swin(x):
        if not use_swin:
            return x
        shift = 0 if (n_swin[0] % 2 == 0 or not swin_shift) else swin_window // 2
        n_swin[0] += 1
        return SwinBlock(num_heads=swin_heads, window_size=swin_window, shift_size=shift,
                         name=f'swin_{n_swin[0]}_{"sw" if shift else "w"}')(x)

    skips, x = [], inputs
    for f in fl[:4]:                                       # encoder
        x = conv_block(x, f, multiscale=multiscale)
        if use_se:
            x = se_block(x)
        x = swin(x)
        skips.append(x)
        x = MaxPooling2D((2, 2))(x)

    x = conv_block(x, fl[4], multiscale=multiscale)       # bottleneck
    if use_bottleneck_sa:
        x = self_attention_se_block(x, use_se=use_se)
    elif use_se:
        x = se_block(x)

    for f, s in zip(fl[:4][::-1], skips[::-1]):          # decoder [128, 96, 64, 32]
        up = UpSampling2D((2, 2))(x)
        if use_att_gate:
            s = attention_se_block(s, up, f, use_se=use_se)
        elif use_se:
            s = se_block(s)
        x = Concatenate()([up, s])
        x = conv_block(x, f, multiscale=multiscale)
        x = swin(x)

    outputs = Conv2D(3, 1, padding='same', activation='sigmoid')(x)
    return Model(inputs, outputs, name=name)


def build_dncnn(depth=17, filters=64, name='DnCNN'):
    """Colour DnCNN (Zhang et al. 2017) with residual learning; fully convolutional.
    Used only to retrain the DnCNN baseline under exactly the same data/budget as HSENet."""
    inp = Input((None, None, 3))
    x = Conv2D(filters, 3, padding='same', activation='relu')(inp)
    for _ in range(depth - 2):
        x = Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
    noise = Conv2D(3, 3, padding='same')(x)
    out = Subtract()([inp, noise])
    return Model(inp, out, name=name)


# =============================================================================
# Losses / metrics / schedule -- verbatim from the training notebook
# =============================================================================
def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)


def ssim_metric(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)


def _gauss1d(ksize, sigma):
    g = tf.exp(-tf.square(tf.range(ksize, dtype=tf.float32) - ksize // 2) / (2 * sigma ** 2))
    return g / tf.reduce_sum(g)


class CharbonnierLoss(tf.keras.losses.Loss):
    def __init__(self, eps=1e-3, **kw):
        super().__init__(**kw)
        self.eps = eps

    def call(self, y_true, y_pred):
        return tf.reduce_mean(tf.sqrt(tf.square(y_pred - y_true) + self.eps ** 2))


class SSIMLoss(tf.keras.losses.Loss):
    def __init__(self, window_size=11, max_val=1.0, **kw):
        super().__init__(**kw)
        k = _gauss1d(window_size, 1.5)
        self.window = tf.tensordot(k, k, axes=0)
        self.C1, self.C2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2

    def _f(self, img):
        k = tf.tile(self.window[:, :, None, None], [1, 1, img.shape[-1], 1])
        return tf.nn.depthwise_conv2d(img, k, [1, 1, 1, 1], 'SAME')

    def call(self, y_true, y_pred):
        mu1, mu2 = self._f(y_true), self._f(y_pred)
        s1 = self._f(y_true * y_true) - mu1 ** 2
        s2 = self._f(y_pred * y_pred) - mu2 ** 2
        s12 = self._f(y_true * y_pred) - mu1 * mu2
        m = ((2 * mu1 * mu2 + self.C1) * (2 * s12 + self.C2)) / ((mu1 ** 2 + mu2 ** 2 + self.C1) * (s1 + s2 + self.C2))
        return tf.reduce_mean((1.0 - m) / 2.0)


class EdgeLoss(tf.keras.losses.Loss):
    def __init__(self, **kw):
        super().__init__(**kw)
        k = tf.constant([[0.05, 0.25, 0.4, 0.25, 0.05]], dtype=tf.float32)
        self.kernel = tf.matmul(k, k, transpose_b=True)[:, :, None, None]
        self.charb = CharbonnierLoss()

    def _g(self, img):
        return tf.nn.depthwise_conv2d(img, tf.tile(self.kernel, [1, 1, img.shape[-1], 1]), [1, 1, 1, 1], 'SAME')

    def _lap(self, img):
        f = self._g(img)
        up = tf.image.resize(f[:, ::2, ::2, :], tf.shape(f)[1:3])
        return img - self._g(up)

    def call(self, y_true, y_pred):
        return self.charb(self._lap(y_true), self._lap(y_pred))


def combined_loss(y_true, y_pred):
    """Charbonnier + edge (Laplacian-pyramid Charbonnier) + SSIM loss, equal weights.
    NB: SSIMLoss returns mean((1-SSIM)/2), i.e. HALF of (1-SSIM) -- write Eq. 14 accordingly."""
    return CharbonnierLoss()(y_true, y_pred) + EdgeLoss()(y_true, y_pred) + SSIMLoss()(y_true, y_pred)


def lr_schedule(epoch, lr):
    """What was actually used: constant 1e-4 for epochs 0-10, then x exp(-0.1) every epoch.
    (The paper currently says 'cosine decay' -- correct the text, not the code.)"""
    if epoch > 10:
        lr = lr * tf.math.exp(-0.1)
    return float(lr)


# =============================================================================
# Loading the ORIGINAL ConeNet_v8.keras
# =============================================================================
class SwinTransformerBlock(tf.keras.layers.Layer):
    """Exact copy of the class used when ConeNet_v8.keras was trained/loaded (no call() method,
    therefore an identity layer). Needed only to deserialise the old file."""

    def __init__(self, dim, num_heads, window_size=7, mlp_ratio=4., dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.dim, self.num_heads, self.window_size = dim, num_heads, window_size
        self.mlp_ratio, self.dropout = mlp_ratio, dropout
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.attention = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=dim)
        self.projection = Dense(dim)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.mlp_dense = Dense(int(dim * mlp_ratio), activation='relu')
        self.mlp_output_projection = Dense(dim)
        self.dropout_layer = Dropout(rate=dropout)

    def get_config(self):
        c = super().get_config()
        c.update(dim=self.dim, num_heads=self.num_heads, window_size=self.window_size,
                 mlp_ratio=self.mlp_ratio, dropout=self.dropout)
        return c


CUSTOM_OBJECTS = {
    'SwinTransformerBlock': SwinTransformerBlock, 'SwinBlock': SwinBlock,
    'CharbonnierLoss': CharbonnierLoss, 'EdgeLoss': EdgeLoss, 'SSIMLoss': SSIMLoss,
    'combined_loss': combined_loss, 'psnr_metric': psnr_metric, 'ssim_metric': ssim_metric,
}


def _is_hdf5(path):
    with open(path, 'rb') as f:
        return f.read(8) == b'\x89HDF\r\n\x1a\n'


def load_any(path):
    """Load ConeNet_v8.keras / For Git/HSENet.keras, a model trained by 03_train.py, or the DnCNN .h5.
    NB: ConeNet_v8.keras and HSENet.keras are really HDF5 files with a .keras name (saved by an
    older TF). Newer Keras refuses a non-zip .keras file, so those are loaded through a .h5 copy."""
    import os
    import shutil
    import tempfile
    if path.endswith('.keras') and _is_hdf5(path):
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path)[:-6] + '.h5')
        shutil.copyfile(path, tmp)
        path = tmp
    try:
        return tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False, safe_mode=False)
    except TypeError:  # older Keras without safe_mode
        return tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False)


def count_flops(model, input_shape=(1, 128, 128, 3)):
    """FLOPs of one forward pass at `input_shape` (TF profiler; 1 multiply-add = 2 FLOPs).
    Returns None if the profiler is unavailable."""
    try:
        from tensorflow.python.framework.convert_to_constants import \
            convert_variables_to_constants_v2_as_graph
        fn = tf.function(lambda x: model(x, training=False))
        conc = fn.get_concrete_function(tf.TensorSpec(input_shape, tf.float32))
        frozen, _ = convert_variables_to_constants_v2_as_graph(conc)
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts['output'] = 'none'
        prof = tf.compat.v1.profiler.profile(graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(),
                                             cmd='op', options=opts)
        return int(prof.total_float_ops)
    except Exception as e:  # noqa
        print('[count_flops] profiler failed:', e)
        return None
