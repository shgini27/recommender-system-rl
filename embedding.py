import numpy as np
import pandas as pd
from keras import backend as K
from keras import Sequential
from keras.layers import Dense


class Embeddings:
    def __init__(self, item_embeddings):
        self.products, self.item_embeddings = item_embeddings

    def size(self):
        return self.item_embeddings.shape[1]

    def get_embedding_vector(self):
        return self.item_embeddings

    def get_embedding_product(self):
        return self.products

    def get_embedding(self, index):
        return self.item_embeddings[index]

    def get_product(self, index):
        return self.products[index]

    def get_embedding_by_product(self, product):
        for i in range(len(self.products)):
            if self.products[i] == product:
                return self.item_embeddings[i]

    def get_embedding_by_product_test(self, product):
        return self.item_embeddings[[key for key, val in enumerate(self.products) if val == product]]

    def embed(self, items):
        return np.array([self.get_embedding_by_product(item) for item in items])


class EmbeddingGenerator:
    def __init__(self, train_users, data):
        self.train_users = train_users
        self.data = data.sort_values(by=['date'])
        self.users = self.data['customer_id'].unique()
        self.products = self.data['product_id'].unique()
        self.customer_count = self.data['customer_id'].max() + 1
        self.product_count = self.data['product_id'].max() + 1
        self.ordered_products = {}  # list of rated products by each order

        for customer_id in self.users:
            self.ordered_products[customer_id] = self.data[self.data.customer_id == customer_id]['product_id'].tolist()

        self.m = self.model()

    def model(self, hidden_layer_size=300):
        model = Sequential()
        model.add(Dense(hidden_layer_size, input_shape=(1, self.product_count)))
        model.add(Dense(self.product_count, activation='softmax'))
        model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

        return model

    def generate_input(self, customer_id):
        ordered_products_count = len(self.ordered_products[customer_id])

        # picking random product
        random_index = np.random.randint(0, (ordered_products_count - 1))  # -1 avoids last product

        # setting target
        target = np.zeros((1, self.product_count))
        target[0][self.ordered_products[customer_id][random_index]] = 1

        # setting context
        context = np.zeros((1, self.product_count))
        context[0][self.ordered_products[customer_id][:random_index] + self.ordered_products[customer_id][random_index + 1:]] = 1

        return context, target

    def train(self, epochs, batch_size=2000):
        for i in range(epochs):
            print(f"{i + 1}/{epochs}")
            batch = [self.generate_input(customer_id=np.random.choice(self.train_users)) for _ in range(batch_size)]
            x_train = np.array([b[0] for b in batch])
            y_train = np.array([b[1] for b in batch])
            self.m.fit(x_train, y_train, epochs=1, validation_split=0.3)

    def test(self, test_users, batch_size=2000):
        print(f"total users: {len(test_users)}")
        batch = [self.generate_input(customer_id=np.random.choice(self.train_users)) for _ in range(batch_size)]
        x_test = np.array([b[0] for b in batch])
        y_test = np.array([b[1] for b in batch])

        return self.m.evaluate(x_test, y_test)

    def save_embeddings(self, filename):
        input_placeholder = self.m.input
        outputs = [layer.output for layer in self.m.layers]  # all layer outputs
        functor = K.function([input_placeholder, K.learning_phase()], outputs)  # evaluation function

        # appending embeddings to vectors
        vectors = []
        for product_id in self.products:
            product = np.zeros((1, 1, self.product_count))
            product[0][0][product_id] = 1
            layer_outputs = functor([product])
            vector = [str(v) for v in layer_outputs[0][0][0]]
            vector = '|'.join(vector)
            vectors.append([product_id, vector])

        # save it as .csv file
        embeddings = pd.DataFrame(vectors, columns=['product_id', 'vectors']).astype({'product_id': 'int32'})
        embeddings.to_csv(filename, sep=';', index=False)

