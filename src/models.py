"""The four models from CLAUDE.md, no tuning. Research prototype. Not a medical diagnosis."""
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from src.config import SEED

MODEL_NAMES = ["DNN", "RF", "SVM", "XGBoost"]


class KerasDNN(BaseEstimator, ClassifierMixin):
    """Dense 64-32-1 network with the CLAUDE.md settings, sklearn-style API."""

    def __init__(self, seed=SEED, max_epochs=300, patience=15, val_size=0.15):
        self.seed = seed
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_size = val_size

    def _build(self, n_features):
        import tensorflow as tf
        reg = tf.keras.regularizers.l2(1e-3)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(n_features,)),
            tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=reg),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=reg),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        return model

    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y).astype(int)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=self.val_size, stratify=y, random_state=self.seed)
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
        self.model_ = self._build(X.shape[1])
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience,
                                                restore_best_weights=True)
        hist = self.model_.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=self.max_epochs,
                               batch_size=32, class_weight={0: w[0], 1: w[1]},
                               callbacks=[stop], verbose=0)
        self.epochs_run_ = len(hist.history["loss"])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.model_.predict(np.asarray(X, dtype="float32"), verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


SKEW_LIMIT = 1.5


class SkewLog(BaseEstimator, TransformerMixin):
    """log1p on columns that are non-negative and strongly right-skewed in the TRAINING data.

    Tumour markers such as HE4, CA125 and CA19-9 span several orders of magnitude; a network
    fed standardised raw values is dominated by a few extreme patients.
    """

    def __init__(self, limit=SKEW_LIMIT):
        self.limit = limit

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = [i for i, c in enumerate(X.columns)
                      if X[c].notna().sum() > 3 and X[c].min() >= 0
                      and skew(X[c].dropna()) > self.limit]
        return self

    def transform(self, X):
        A = np.array(pd.DataFrame(X), dtype=float)
        A[:, self.cols_] = np.log1p(A[:, self.cols_])
        return A


class BagDNN(BaseEstimator, ClassifierMixin):
    """Average of n DNNs that differ only in their seed (same architecture as the paper)."""

    def __init__(self, n=5, seed=SEED):
        self.n = n
        self.seed = seed

    def fit(self, X, y):
        self.nets_ = [KerasDNN(seed=self.seed + i).fit(X, y) for i in range(self.n)]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.nets_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _prep():
    return [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]


def make_model(name: str, seed: int = SEED):
    if name == "DNN":
        return Pipeline(_prep() + [("clf", KerasDNN(seed=seed))])
    if name == "RF":
        return Pipeline(_prep() + [("clf", RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1))])
    if name == "SVM":
        # SVC(probability=True) is deprecated in scikit-learn 1.9+; CLAUDE.md fallback.
        svc = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                  random_state=seed)
        return Pipeline(_prep() + [("clf", CalibratedClassifierCV(
            svc, method="sigmoid", ensemble=False))])
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed,
                             eval_metric="logloss", n_jobs=1)
    raise ValueError(name)


def save_model(model, name, path=None):
    """Save a fitted model to models/. The Keras network is stored as .keras next to the rest."""
    import joblib
    from src.config import MODELS_DIR
    d = path or MODELS_DIR
    d.mkdir(parents=True, exist_ok=True)
    if name == "DNN":
        net = model.named_steps["clf"].model_
        net.save(d / "dnn_net.keras")
        model.named_steps["clf"].model_ = None
        joblib.dump(model, d / "dnn_pipeline.joblib")
        model.named_steps["clf"].model_ = net
    else:
        joblib.dump(model, d / f"{name.lower()}.joblib")


def load_model(name, path=None):
    import joblib
    from src.config import MODELS_DIR
    d = path or MODELS_DIR
    if name == "DNN":
        import tensorflow as tf
        model = joblib.load(d / "dnn_pipeline.joblib")
        model.named_steps["clf"].model_ = tf.keras.models.load_model(d / "dnn_net.keras")
        return model
    return joblib.load(d / f"{name.lower()}.joblib")


# ---- main model of this project: DNN (paper architecture) + log markers + 5 seeds -------------
MAIN_NETS = 5


def make_main_dnn(seed: int = SEED):
    """The DNN used for the app and device. Chosen on development CV only (src/improve_dnn.py)."""
    return Pipeline([("log", SkewLog()), ("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("clf", BagDNN(n=MAIN_NETS, seed=seed))])


def save_main_dnn(model, path=None):
    import joblib
    from src.config import MODELS_DIR
    d = path or MODELS_DIR
    d.mkdir(parents=True, exist_ok=True)
    bag = model.named_steps["clf"]
    for i, net in enumerate(bag.nets_):
        net.model_.save(d / f"dnn_main_{i}.keras")
    held = [net.model_ for net in bag.nets_]
    for net in bag.nets_:
        net.model_ = None
    joblib.dump(model, d / "dnn_main.joblib")
    for net, k in zip(bag.nets_, held):
        net.model_ = k


def load_main_dnn(path=None):
    import joblib
    import tensorflow as tf
    from src.config import MODELS_DIR
    d = path or MODELS_DIR
    model = joblib.load(d / "dnn_main.joblib")
    for i, net in enumerate(model.named_steps["clf"].nets_):
        net.model_ = tf.keras.models.load_model(d / f"dnn_main_{i}.keras")
    return model
