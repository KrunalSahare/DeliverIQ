"""Scikit-learn compatible TensorFlow models used by the CV pipeline."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _KerasBase(BaseEstimator):
    def __init__(self, epochs=60, batch_size=64, patience=8, random_state=42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state

    def _build(self, n_features, output_units, activation, loss):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.random_state)
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(n_features,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(output_units, activation=activation),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss=loss)
        return model

    def _fit_model(self, X, y, output_units, activation, loss, class_weight=None):
        import tensorflow as tf
        matrix = np.asarray(X, dtype=np.float32)
        self.model_ = self._build(matrix.shape[1], output_units, activation, loss)
        callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience,
                                                     restore_best_weights=True)
        self.model_.fit(matrix, np.asarray(y), epochs=self.epochs, batch_size=self.batch_size,
                        validation_split=0.15, callbacks=[callback], verbose=0,
                        class_weight=class_weight)
        return matrix


class KerasRegressor(RegressorMixin, _KerasBase):
    def fit(self, X, y):
        self._fit_model(X, y, 1, "linear", "mse")
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32), verbose=0).reshape(-1)


class KerasClassifier(ClassifierMixin, _KerasBase):
    def fit(self, X, y):
        from sklearn.utils.class_weight import compute_class_weight
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        weights = compute_class_weight(class_weight="balanced", classes=self.classes_, y=y)
        class_weight = {int(label): float(weight) for label, weight in zip(self.classes_, weights)}
        self._fit_model(X, y, 1, "sigmoid", "binary_crossentropy", class_weight)
        return self

    def predict_proba(self, X):
        p = self.model_.predict(np.asarray(X, dtype=np.float32), verbose=0).reshape(-1)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
