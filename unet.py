"""Deep learning: a small U-Net that learns its own features and predicts the lung mask directly.

The network works at 128 x 128 (half the pipeline resolution) to keep training fast on a CPU;
its output is resized back to 256 x 256 and goes through the same post-processing as the other methods.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

NET_SIZE = 128


def conv_block(x, filters):
    """Two 3x3 convolutions with ReLU: the basic building block of the U-Net."""
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def build_unet(base=16):
    """Encoder-decoder with skip connections: 3 down-sampling steps, 3 up-sampling steps."""
    inp = layers.Input((NET_SIZE, NET_SIZE, 1))
    c1 = conv_block(inp, base)
    c2 = conv_block(layers.MaxPooling2D()(c1), base * 2)
    c3 = conv_block(layers.MaxPooling2D()(c2), base * 4)
    b = conv_block(layers.MaxPooling2D()(c3), base * 8)
    u3 = conv_block(layers.Concatenate()([layers.UpSampling2D()(b), c3]), base * 4)
    u2 = conv_block(layers.Concatenate()([layers.UpSampling2D()(u3), c2]), base * 2)
    u1 = conv_block(layers.Concatenate()([layers.UpSampling2D()(u2), c1]), base)
    out = layers.Conv2D(1, 1, activation="sigmoid")(u1)
    return Model(inp, out, name="small_unet")


def dice_loss(y_true, y_pred, eps=1.0):
    """1 - Dice overlap between predicted and true masks (handles the small-lung / large-background imbalance)."""
    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    total = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
    return 1.0 - tf.reduce_mean((2.0 * inter + eps) / (total + eps))


def bce_dice_loss(y_true, y_pred):
    """Training loss: binary cross-entropy (per pixel) + Dice loss (whole mask)."""
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred)) + dice_loss(y_true, y_pred)


def to_net(img):
    """Resize a 256x256 image to the network size and scale it to [0, 1]."""
    return cv2.resize(img, (NET_SIZE, NET_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0


def mask_to_net(mask):
    """Resize a mask to the network size (nearest neighbour keeps it binary)."""
    return cv2.resize(mask.astype(np.uint8), (NET_SIZE, NET_SIZE), interpolation=cv2.INTER_NEAREST).astype(np.float32)[..., None]


class UNetSegmenter:
    """Wraps the U-Net: training, prediction, saving and loading."""

    def __init__(self, seed=0):
        """Fix the random seed and build an untrained U-Net."""
        tf.keras.utils.set_random_seed(seed)
        self.model = build_unet()

    def fit(self, train_imgs, train_masks, val_imgs, val_masks, epochs=40, batch=8, verbose=0):
        """Train on full slices and masks; the validation set is used for early stopping."""
        X = np.stack([to_net(i) for i in train_imgs]); Y = np.stack([mask_to_net(m) for m in train_masks])
        Xv = np.stack([to_net(i) for i in val_imgs]); Yv = np.stack([mask_to_net(m) for m in val_masks])

        def augment(x, y):
            """Random left-right flip and small shift, applied to image and mask together."""
            # geometric augmentation: random left-right flip and a small random shift
            flip = tf.random.uniform(()) > 0.5
            x = tf.cond(flip, lambda: tf.image.flip_left_right(x), lambda: x)
            y = tf.cond(flip, lambda: tf.image.flip_left_right(y), lambda: y)
            xy = tf.concat([x, y], -1)
            xy = tf.image.resize_with_crop_or_pad(xy, NET_SIZE + 8, NET_SIZE + 8)
            xy = tf.image.random_crop(xy, (NET_SIZE, NET_SIZE, 2))
            return xy[..., :1], xy[..., 1:]

        ds = (tf.data.Dataset.from_tensor_slices((X, Y)).shuffle(len(X), seed=0)
              .map(augment).batch(batch).prefetch(2))
        self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice_loss)
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        self.history = self.model.fit(ds, validation_data=(Xv, Yv), epochs=epochs, callbacks=[stop], verbose=verbose)
        self.epochs_run = len(self.history.history["loss"])
        self.n_params = int(self.model.count_params())
        return self

    def predict_prob(self, img):
        """Lung probability for every pixel, resized back to the input size."""
        p = self.model(to_net(img)[None], training=False).numpy()[0, ..., 0]
        return cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

    def predict(self, img, feats=None):
        """Boolean lung mask (probability > 0.5)."""
        return self.predict_prob(img) > 0.5

    def save(self, path):
        """Save the trained network to a .keras file."""
        self.model.save(path)

    @classmethod
    def load(cls, path):
        """Load a network saved with save()."""
        obj = cls.__new__(cls)
        obj.model = tf.keras.models.load_model(path, compile=False)
        return obj
