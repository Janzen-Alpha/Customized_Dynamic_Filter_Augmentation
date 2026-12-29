import numpy as np
from sklearn.neighbors import KNeighborsRegressor


class KNNForecaster:
    def __init__(self, k=5, weights="distance"):
        self.k = k
        self.weights = weights

    def predict(self, X, y, xq):
        model = KNeighborsRegressor(n_neighbors=self.k, weights=self.weights)
        model.fit(X, y)
        return float(model.predict(np.asarray(xq).reshape(1, -1))[0])


def knn_predict(X, y, xq, k=5):
    return KNNForecaster(k).predict(X, y, xq)
