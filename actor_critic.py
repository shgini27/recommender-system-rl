import numpy as np
import random
from keras import backend as K
from keras.layers import Dense, Input
from keras import Model
from keras.optimizers import Adam
from keras.models import load_model


class Agent(object):
    def __init__(self, alpha, beta, gamma=0.99, layer1_size=1024, layer2_size=512, history_length=5, n_actions=3,
                 batch_size=300, models_summary=False):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.fc1_dims = layer1_size
        self.fc2_dims = layer2_size
        self.history_length = history_length
        self.n_actions = n_actions
        self.batch_size = batch_size
        self.models_summary = models_summary

        self.actor, self.critic, self.policy = self.build_actor_critic_network()

    def build_actor_critic_network(self):
        input_layer = Input(shape=(self.history_length, self.batch_size), name='input')
        delta = Input(shape=(self.history_length, 1), name='delta')
        layer1 = Dense(self.fc1_dims, activation='relu', name='hidden1')(input_layer)
        layer2 = Dense(self.fc2_dims, activation='relu', name='hidden2')(layer1)
        probabilities = Dense(self.batch_size, activation='softmax', name='probabilities')(layer2)
        values = Dense(1, activation='linear', name='output')(layer2)

        # our custom loss function
        # https://medium.com/@Bloomore/how-to-write-a-custom-loss-function-with-additional-arguments-in-keras-5f193929f7a0
        # self.loss = tf.reduce_mean(tf.squared_difference(self.expected_reward, self.critic_Q_value))
        def custom_loss(y_true, y_pred):
            out = K.clip(y_pred, 1e-8, 1 - 1e-8)
            # log_likelihood = y_true * K.log(out)
            '''
            log_likelihood = (6, 5 ,300) * K.log((6, 3, 300))
            delta = (6, 5, 1)
            '''

            # return K.sum(-log_likelihood * delta)
            return K.sum(out * delta)

        # Actor Network with custom loss function
        actor = Model(inputs=[input_layer, delta], outputs=[probabilities], name='actor')
        actor.compile(optimizer=Adam(lr=self.alpha), loss=custom_loss)

        # Critic Network
        critic = Model(inputs=[input_layer], outputs=[values], name='critic')
        critic.compile(optimizer=Adam(lr=self.beta), loss='mean_squared_error')

        # Policy (we don't compile this as we will not do back-propagation on this)
        policy = Model(inputs=[input_layer], outputs=[probabilities], name='policy')

        if self.models_summary:
            actor.summary()
            critic.summary()
            policy.summary()

        return actor, critic, policy

    def recommendations(self, states, embeddings):
        # state = observation[np.newaxis, :]
        # probabilities = self.policy.predict(state)

        batch_size = states.shape[0]

        probabilities = self.policy.predict(states)

        def calculate_score(weights, embedding):
            '''
            Args:
            weights: w_t^k shape = (embedding_size,).
            embedding: e_i shape = (embedding_size,).
            Returns:
            score of the product i: score_i = w_t^k.e_i^T shape = (1,).
            '''

            return np.dot(weights, embedding.T)

        # Products scores
        scores = np.array([[[calculate_score(probabilities[i][k], embedding) for embedding in
                             embeddings.get_embedding_vector()] for k in range(self.n_actions)] for i in
                           range(batch_size)])

        # return a_t
        return np.array([[embeddings.get_embedding(np.argmax(scores[i][k])) for k in range(self.n_actions)] for i in
                         range(batch_size)])

    def learn_recommend(self, replay_memory, embeddings, batch_size, done):
        # Sample minibatch of N transitions (s, a, r, s′)
        samples = replay_memory.sample_batch(batch_size)

        states = np.array([s[0] for s in samples])
        actions = np.array([s[1] for s in samples])
        rewards = np.array([s[2] for s in samples])
        states_ = np.array([s[3] for s in samples])

        # Generate a′ by target Actor network
        states = states.reshape(batch_size, -1, embeddings.size())
        # actions_ = self.recommendations(states, embeddings).reshape(-1, (self.n_actions * embeddings.size()))
        actions_ = self.recommendations(states, embeddings)

        critic_values = self.critic.predict(states)

        states_ = states_.reshape(batch_size, -1, embeddings.size())
        critic_values_ = self.critic.predict(states_)

        '''
        (6, 5, 6) = (6,) * (6,5,1)
        '''
        # rewards = rewards.reshape(-1, 1)
        # y = r + discount_factor * target_value
        targets = np.zeros((batch_size, self.history_length, 1))
        for i in range(len(rewards)):
            targets[i] = rewards[i] + self.gamma * critic_values_[i] * (1 - int(done))
        # targets = rewards + self.gamma * critic_values_ * (1 - int(done))
        delta = targets - critic_values

        self.actor.fit([states, delta], actions_, verbose=1)
        self.critic.fit(states, targets, verbose=1)

    def save_models(self):
        self.actor.save('actor_model.h5')
        self.critic.save('critic_model.h5')
        self.policy.save('policy_model.h5')

    def load_models(self):
        self.actor = load_model('actor_model.h5')
        self.critic = load_model('critic_model.h5')
        self.policy = load_model('policy_model.h5')


class ReplayMemory:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.buffer = []

    def add(self, state, action, reward, n_state):
        self.buffer.append([state, action, reward, n_state])
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

    def size(self):
        return len(self.buffer)

    def sample_batch(self, batch_size):
        return random.sample(self.buffer, batch_size)
