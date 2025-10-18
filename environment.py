import pandas as pd
import numpy as np
from my_enums import RewardType


class Environment:
    def __init__(self, data, embeddings, alpha, gamma, fixed_length):
        self.embeddings = embeddings
        self.alpha = alpha
        self.gamma = gamma
        self.fixed_length = fixed_length

        self.embedded_data = pd.DataFrame()

        self.embedded_data['state'] = [np.array([embeddings.get_embedding_by_product(product_id) for product_id in row['state']])
                                       for _, row in data.iterrows()]
        self.embedded_data['action'] = [np.array([embeddings.get_embedding_by_product(product_id) for product_id in row['action']])
                                        for _, row in data.iterrows()]
        self.embedded_data['reward'] = data['reward']

        self.current_state = self.reset()
        self.groups = self.get_groups()

    def reset(self):
        self.init_state = self.embedded_data['state'].sample(1).values[0]

        return self.init_state

    def step(self, actions):
        simulated_reward, cumulated_reward = self.simulate_rewards(self.current_state.reshape((1, -1)),
                                                                   actions.reshape((1, -1)))

        for k in range(len(simulated_reward)):
            if simulated_reward[k] > 0:
                self.current_state = np.append(self.current_state, [actions[k]], axis=0)
                if self.fixed_length:
                    self.current_state = np.delete(self.current_state, 0, axis=0)

        return cumulated_reward, self.current_state

    def get_groups(self):
        groups = []

        for rewards, group in self.embedded_data.groupby(['reward']):
            size = group.shape[0]
            states = np.array(list(group['state'].values))
            actions = np.array(list(group['action'].values))

            groups.append({
                'size': size,
                'rewards': rewards,
                'average_state': (np.sum(states / np.linalg.norm(states, 2, axis=1)[:, np.newaxis], axis=0) / size).reshape((1, -1)),  # s_x^-
                'average_action': (np.sum(actions / np.linalg.norm(actions, 2, axis=1)[:, np.newaxis], axis=0) / size).reshape((1, -1))  # a_x^-
            })

        return groups

    def simulate_rewards(self, current_state, chosen_actions, reward_type=RewardType.GROUPED_COSINE):

        def cosine_state_action(s_t, a_t, s_i, a_i):
            cosine_state = np.dot(s_t, s_i.T) / (np.linalg.norm(s_t, 2)) * (np.linalg.norm(s_i, 2))
            cosine_action = np.dot(a_t, a_i.T) / (np.linalg.norm(a_t, 2)) * (np.linalg.norm(a_i, 2))

            return (self.alpha * cosine_state + (1 - self.alpha) * cosine_action).reshape((1,))

        probabilities = []
        if reward_type == RewardType.NORMAL:
            probabilities = [cosine_state_action(current_state, chosen_actions, row['state'], row['action']) for _, row in self.embedded_data.iterrows()]
        elif reward_type == RewardType.GROUPED_AVERAGE:
            probabilities = np.array([g['size'] for g in self.groups]) * [(self.alpha * (np.dot(current_state, g['average_state'].T) / np.linalg.norm(current_state, 2)) + (1 - self.alpha) * (np.dot(chosen_actions, g['average_action'].T) / np.linalg.norm(chosen_actions, 2))) for g in self.groups]
        elif reward_type == RewardType.GROUPED_COSINE:
            probabilities = [cosine_state_action(current_state, chosen_actions, g['average_state'], g['average_action']) for g in self.groups]

        # Normalize
        probabilities = np.array(probabilities) / sum(probabilities)

        # get most probable reward
        returned_rewards = []
        if reward_type == RewardType.NORMAL:
            returned_rewards = self.embedded_data.iloc[np.argmax(probabilities)]['reward']
        elif reward_type in [RewardType.GROUPED_AVERAGE, RewardType.GROUPED_COSINE]:
            returned_rewards = self.groups[np.argmax(probabilities)]['rewards']

        def overall_reward(rewards, gamma):
            return np.sum([gamma ** k * reward for k, reward in enumerate(rewards)])

        cumulated_reward = 0
        if reward_type == [RewardType.NORMAL, RewardType.GROUPED_AVERAGE]:
            cumulated_reward = overall_reward(returned_rewards, self.gamma)
        elif reward_type == RewardType.GROUPED_COSINE:
            # get probability weighted cumulated reward
            cumulated_reward = np.sum(
                [p * overall_reward(g['rewards'], self.gamma) for p, g in zip(probabilities, self.groups)])

        return returned_rewards, cumulated_reward
