import random
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class DataGenerator:
    def __init__(self, data_path, product_path):
        self.data = self.load_dataset(data_path, product_path)
        self.users = self.data['customer_id'].unique()
        self.history = self.gen_history()
        self.train = []
        self.test = []
        self.user_train = []
        self.user_test = []

    def load_product_data(self, product_path):
        product = pd.read_csv(product_path)
        product = product[product.viewed >= 50]  # focus on the product has good popularity (if views more than 50)

        return product

    def load_user_data(self, data_path):
        user = pd.read_csv(data_path, nrows=100000)

        # rating = 1 if user bought 0 if returned
        user['rating'] = user.is_return.astype(int) * -1 + 1

        return user

    def load_dataset(self, data_path, product_path):
        product = self.load_product_data(product_path)
        data = self.load_user_data(data_path)
        data = pd.merge(data, product, how='inner', left_on=['ordered_product_id'], right_on=['product_id'])
        # data = data.groupby(['customer_id', 'order_status_id']).filter(
        #     lambda x: len(x) == 1 or len(x) == 5 or len(x) == 7 or len(x) == 11 or len(
        #         x) == 19)

        return data

    def gen_history(self):
        historic_users = []
        for i, u in enumerate(self.users):
            temp = self.data[self.data['customer_id'] == u]
            temp = temp.sort_values('activity_sequence').reset_index()  # order_id
            temp.drop('index', axis=1, inplace=True)
            historic_users.append(temp)

        return historic_users

    def sample_history(self, user_history, action_ratio=0.7, max_sample_by_user=10, max_state=10, max_action=5,
                       state_numbers=[], action_numbers=[]):
        n = len(user_history)
        sep = int(action_ratio * n)
        samples_number = random.randint(1, max_sample_by_user)

        if not state_numbers:
            state_numbers = [min(random.randint(1, sep), max_state) for _ in range(samples_number)]
        if not action_numbers:
            action_numbers = [min(random.randint(1, n - sep), max_action) for _ in range(samples_number)]
        assert len(state_numbers) == len(action_numbers)

        states = []
        actions = []
        # select samples from history
        for i in range(len(state_numbers)):
            sample_states = user_history.iloc[0:sep].sample(state_numbers[i])
            sample_actions = user_history.iloc[-(n - sep):].sample(action_numbers[i])

            sample_state = []
            sample_action = []
            for j in range(state_numbers[i]):
                row = sample_states.iloc[j]

                # format state
                state = str(row.loc['product_id']) + '&' + str(row.loc['rating'].astype('int64'))
                sample_state.append(state)

            for j in range(action_numbers[i]):
                row = sample_actions.iloc[j]

                # format action
                action = str(row.loc['product_id']) + '&' + str(row.loc['rating'].astype('int64'))
                sample_action.append(action)

            states.append(sample_state)
            actions.append(sample_action)

        return states, actions

    def generate_train_and_test_sets(self, train_ratio, seed=None):
        n = len(self.history)
        if seed is not None:
            random.Random(seed).shuffle(self.history)
        else:
            random.shuffle(self.history)

        self.train = self.history[:int((train_ratio * n))]
        self.test = self.history[int((train_ratio * n)):]

        self.user_train = [h.iloc[0, 1] for h in self.train]
        self.user_test = [h.iloc[0, 1] for h in self.test]

    def write_csv(self, filename, history_to_write, delimiter=';', action_ratio=0.7, max_sample_by_user=10,
                  max_state=10, max_action=5, state_numbers=[], action_numbers=[]):
        with open(filename, mode='w') as file:
            file_writer = csv.writer(file, delimiter=delimiter)
            file_writer.writerow(['state', 'action_reward', 'n_state'])

            for user_history in history_to_write:
                states, actions = self.sample_history(user_history, action_ratio, max_sample_by_user, max_state,
                                                      max_action, state_numbers, action_numbers)
                for i in range(len(states)):
                    # format state
                    state_string = '|'.join(states[i])

                    # format action
                    action_string = '|'.join(actions[i])

                    # format n_state
                    n_state_string = state_string + '|' + action_string

                    # write row to the file
                    file_writer.writerow([state_string, action_string, n_state_string])


# Noise class for actor predictions in training
class Noise:
    def __init__(self, action_space_size, mu=0, theta=0.5, sigma=0.2):
        self.action_space_size = action_space_size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_space_size) * self.mu

    def get(self):
        self.state += self.theta * (self.mu - self.state) + self.sigma * np.random.rand(self.action_space_size)
        return self.state


def read_file(data_path):
    data = pd.read_csv(data_path, sep=';')

    for col in ['state', 'n_state', 'action_reward']:
        data[col] = [np.array([[np.int(float(k)) for k in ee.split('&')] for ee in e.split('|')]) for e in data[col]]

    for col in ['state', 'n_state']:
        data[col] = [np.array([e[0] for e in l]) for l in data[col]]

    data['action'] = [[e[0] for e in l] for l in data['action_reward']]
    data['reward'] = [tuple(e[1] for e in l) for l in data['action_reward']]
    data.drop(columns=['action_reward'], inplace=True)

    return data


def read_embeddings(embeddings_path):
    embeddings = pd.read_csv(embeddings_path, sep=';')

    embeddings_vec = np.array([[np.float64(k) for k in e.split('|')] for e in embeddings['vectors']])
    embeddings_p = np.array([np.int(e) for e in embeddings['product_id']])

    return embeddings_p, embeddings_vec


def plot_learning_curve(x, scores, figure_file):
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i - 100):(i + 1)])
    plt.plot(x, running_avg)
    plt.title('Running average of previous 100 scores')
    plt.savefig(figure_file)


def recommendations(policy, states, number_actions, embeddings):
        batch_size = states.shape[0]

        probabilities = policy.predict(states)

        def calculate_score(weights, embedding):
            return np.dot(weights, embedding.T)

        # Products scores
        scores = np.array([[[calculate_score(probabilities[i][k], embedding) for embedding in
                             embeddings.get_embedding_vector()] for k in range(number_actions)] for i in
                           range(batch_size)])

        return np.array([[embeddings.get_embedding(np.argmax(scores[i][k])) for k in range(number_actions)] for i in
                         range(batch_size)])
