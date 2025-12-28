import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from KiwanMiniNN import HyperparameterTuning

def main():
    X, y = load_iris(return_X_y=True)
    x_train, x_test, t_train, t_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    tuner = HyperparameterTuning(x_train, t_train, x_test, t_test)
    best_params, best_score = tuner.search(epochs=20)

    print("Best params:", best_params)
    print("Best score:", best_score)

if __name__ == "__main__":
    main()
