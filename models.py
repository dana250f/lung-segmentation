"""Pattern recognition: three ways to label each pixel as 'air/lung' (True) or 'tissue' (False).

- Otsu     : baseline, one threshold on intensity, no training
- k-means  : clustering of the three features into three groups, no training
- SVM      : RBF-kernel Support Vector Machine trained on labelled pixels
"""

import cv2
import joblib
import numpy as np
from skimage.filters import threshold_otsu
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def otsu_predict(img, feats=None):
    """Pixels darker than the Otsu threshold are air."""
    return img < threshold_otsu(img)


def kmeans_predict(img, feats, k=3, weights=(2.0, 1.0, 1.0)):
    """Cluster pixels into k = 3 groups on the standardised features.

    Intensity is the strongest cue, so it gets double weight. The brightest cluster
    is body tissue; every other cluster (outside air, lung, lung texture) is kept as air.
    """
    X = feats.reshape(-1, feats.shape[-1])
    X = (X - X.mean(0)) / (X.std(0) + 1e-6) * np.asarray(weights, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(0)
    _, labels, _ = cv2.kmeans(X.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(img.shape)
    means = [img[labels == c].mean() if (labels == c).any() else 0 for c in range(k)]
    return labels != int(np.argmax(means))


class SVMPixelClassifier:
    """SVM that labels each pixel as lung or not, from its three features.

    Training uses a balanced random sample of pixels from each training image:
    positives come from the expert lung mask, negatives from the rest of the body.
    Air outside the body is not sampled, because it looks exactly like lung locally;
    it is removed later by the shared post-processing (border removal).
    """

    def __init__(self, C=1.0, gamma="scale", per_image=60, seed=0):
        """Create the scaler + RBF-SVM pipeline; per_image = pixels sampled from each training slice."""
        self.model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=gamma))
        self.per_image = per_image
        self.rng = np.random.default_rng(seed)

    def _sample(self, feats, lung, region):
        """Pick a balanced random sample of lung and non-lung (body) pixels from one slice."""
        pos = np.flatnonzero(lung)
        neg = np.flatnonzero(region & ~lung)
        k = self.per_image // 2
        idx = np.r_[self.rng.choice(pos, min(k, len(pos)), replace=False),
                    self.rng.choice(neg, min(k, len(neg)), replace=False)]
        y = np.r_[np.ones(min(k, len(pos)), bool), np.zeros(min(k, len(neg)), bool)]
        return feats.reshape(-1, feats.shape[-1])[idx], y

    def fit(self, feature_maps, lung_masks, regions):
        """Train the SVM on a balanced sample of pixels from every training slice."""
        Xs, ys = zip(*(self._sample(f, m, r) for f, m, r in zip(feature_maps, lung_masks, regions)))
        X, y = np.vstack(Xs), np.concatenate(ys)
        self.model.fit(X, y)
        self.n_train_pixels = len(y)
        self.n_support = int(self.model[-1].n_support_.sum())
        return self

    def predict(self, img, feats):
        """Classify every pixel of one slice; returns a boolean lung mask."""
        X = feats.reshape(-1, feats.shape[-1])
        return self.model.predict(X).reshape(img.shape).astype(bool)

    def save(self, path):
        """Save the trained model to a file."""
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path):
        """Load a model saved with save()."""
        obj = cls()
        obj.model = joblib.load(path)
        return obj
