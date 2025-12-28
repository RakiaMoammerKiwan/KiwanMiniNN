import numpy as np

from ..models import KiwanMiniNN
from ..optimizers import SGD
from ..training import Trainer

class HyperparameterTuning:
    def __init__(self, x_train, t_train, x_test, t_test):
        self.x_train = x_train
        self.t_train = t_train
        self.x_test = x_test
        self.t_test = t_test

        self.learning_rates = [0.1, 0.01]
        self.batch_sizes = [16, 32]
        self.activations_list = [["relu"], ["sigmoid"]]

        self.results = []
        self.best_score = 0.0
        self.best_params = None

    def search(self, epochs=20):
        input_dim = self.x_train.shape[1]
        if self.t_train.ndim != 1:
            output_dim = self.t_train.shape[1]
        else:
            output_dim = np.max(self.t_train) + 1

        for lr in self.learning_rates:
            for batch_size in self.batch_sizes:
                for activations in self.activations_list:
                  
                    # هون عم جرّب كل الاحتمالات وبشوف أياه بيعطي نتيجة أحسن
                    print("running experiment with lr =", lr, "batch =", batch_size)
                    layer_sizes = [input_dim, 16, output_dim]
                    network = KiwanMiniNN(layer_sizes, activations)
                    optimizer = SGD(lr=lr)
                    trainer = Trainer(network, optimizer, self.x_train, self.t_train, self.x_test, self.t_test, epochs, batch_size, verbose=False)
                    trainer.fit()

                    acc = network.accuracy(self.x_test, self.t_test)
                    result = {
                    "lr": lr,
                    "batch_size": batch_size,
                    "activations": activations,
                    "layer_sizes": layer_sizes,
                    "epochs": epochs,
                    "accuracy": acc
                    }
                    self.results.append(result)
                    if acc > self.best_score:
                        self.best_score = acc
                        self.best_params = result

        return self.best_params, self.best_score



X, y = load_iris(return_X_y=True)

x_train, x_test, t_train, t_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test  = scaler.transform(x_test)

print(x_train.shape, t_train.shape, x_test.shape, t_test.shape)


tuner = HyperparameterTuning(x_train, t_train, x_test, t_test)
best_params, best_score = tuner.search(epochs=20)

print("Best params:", best_params)
print("Best score:", best_score)


for r in tuner.results:
    print(r)

best = max(tuner.results, key=lambda r: r["accuracy"])
print("Best from results:", best)
