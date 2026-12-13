"""The four models from CLAUDE.md, no tuning. Research prototype. Not a medical diagnosis."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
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
