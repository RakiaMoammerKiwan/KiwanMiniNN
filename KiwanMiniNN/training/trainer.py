import numpy as np

class Trainer:
    def __init__(self, network, optimizer, x_train, t_train, x_test, t_test, epochs, batch_size, verbose=True):
        self.network = network
        self.optimizer = optimizer
        self.x_train = x_train
        self.t_train = t_train
        self.x_test = x_test
        self.t_test = t_test
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.train_loss_list = []
        self.train_acc_list = []
        self.test_acc_list = []
        self.train_size = x_train.shape[0]
        self.iter_per_epoch = (self.train_size // batch_size) + 1
        
    def train_step(self):
        batch_mask = np.random.choice(self.train_size, self.batch_size)
        x_batch = self.x_train[batch_mask]
        t_batch = self.t_train[batch_mask]

        grads = self.network.gradient(x_batch, t_batch)
        

        loss = self.network.loss(x_batch, t_batch)
        self.train_loss_list.append(loss)

        self.optimizer.update(self.network.params, grads)
        return loss
        
    def fit(self):
        for epoch in range(self.epochs):
            for it in range(self.iter_per_epoch):
                loss = self.train_step()
                 
            train_acc = self.network.accuracy(self.x_train, self.t_train)
            self.train_acc_list.append(train_acc)
         
            if self.x_test is not None and self.t_test is not None:
                test_acc= self.network.accuracy(self.x_test, self.t_test)
                self.test_acc_list.append(test_acc)
                     
            if self.verbose:
               if self.x_test is not None and self.t_test is not None:
                   print(epoch, loss, train_acc, test_acc)
               else:
                   print(epoch, loss, train_acc)
