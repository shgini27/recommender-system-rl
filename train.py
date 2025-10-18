import time
import numpy as np
from my_utils import DataGenerator, Noise, read_embeddings, read_file, plot_learning_curve
from embedding import EmbeddingGenerator, Embeddings
from environment import Environment
from actor_critic import Agent, ReplayMemory


def train_agent(user_activity_file, product_file, train_set_file, test_set_file, embedding_file, alpha, beta, gamma,
                episodes, rounds, train_ratio=0.7, seed=32, history_length=5, number_actions=3,
                generate_embeddings=False, buffer_size=10000, batch_size=6):
    data_generator = DataGenerator(user_activity_file, product_file)
    data_generator.generate_train_and_test_sets(train_ratio=train_ratio, seed=seed)
    data_generator.write_csv(train_set_file, data_generator.train, state_numbers=[history_length],
                             action_numbers=[number_actions])
    data_generator.write_csv(test_set_file, data_generator.test, state_numbers=[history_length],
                             action_numbers=[number_actions])

    if generate_embeddings:
        embedding_generator = EmbeddingGenerator(data_generator.user_train, data_generator.data)
        embedding_generator.train(epochs=150)
        embedding_generator.save_embeddings(embedding_file)

    train_data = read_file(train_set_file)
    train_embeddings = Embeddings(read_embeddings(embedding_file))
    embedding_size = train_embeddings.size()

    env = Environment(data=train_data, embeddings=train_embeddings, alpha=alpha, gamma=gamma, fixed_length=True)

    agent = Agent(alpha=alpha, beta=beta, n_actions=number_actions, batch_size=embedding_size)

    # Initialize the capacity of replay memory D'
    replay_memory = ReplayMemory(buffer_size)  # Memory D
    replay = False

    score_history = []

    start_time = time.time()
    for i in range(episodes):
        done = False
        score = 0

        observation = env.reset()

        if (i + 1) % 10 == 0:
            env.groups = env.get_groups()

        exploration_noise = Noise(history_length * embedding_size)  # number_actions

        for r in range(rounds):
            noisy_state = observation.reshape(1, -1) + exploration_noise.get().reshape(1, -1)

            noisy_state = noisy_state.reshape(-1, embedding_size)[np.newaxis, :]
            actions = agent.recommendations(noisy_state, train_embeddings)

            actions = actions.reshape(number_actions, embedding_size)

            reward, observation_ = env.step(actions)

            # 'Store transition (s_t, a_t, r_t, s_t+1)
            replay_memory.add(observation.reshape(history_length * embedding_size),
                              actions.reshape(number_actions * embedding_size),
                              reward,
                              observation_.reshape(history_length * embedding_size))

            observation = observation_  # Set s_t = s_t+1'

            score += reward  # increase of state in the end of the episode

            # Parameter Updating Stage'
            if replay_memory.size() >= batch_size:  # Experience replay
                replay = True
                agent.learn_recommend(replay_memory, train_embeddings, batch_size, done)

        score_history.append(score)
        average_score = np.mean(score_history[-100:])

        str_loss = str(f"Score: {score}, Average score: {average_score}")
        print(f"Episode {i + 1}/{episodes} Time = {time.time() - start_time} " + (str_loss if replay else 'No replay'))

        filename = 'akyol-recommendation-actor-critic.png'
        plot_learning_curve(score_history, score_history, figure_file=filename)

        start_time = time.time()

    agent.save_models()
