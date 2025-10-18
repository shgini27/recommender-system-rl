import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model
from sklearn.metrics.pairwise import cosine_similarity
from embedding import Embeddings
from my_utils import DataGenerator, read_embeddings, recommendations


def test_model(dataset, product_features, embeddings_file, product_columns, history_length=5, number_actions=3,
               rounds=50):
    data_generator = DataGenerator(dataset, product_features)
    data_generator.generate_train_and_test_sets(train_ratio=0.7, seed=32)

    embeddings = Embeddings(read_embeddings(embeddings_file))

    # here we loading model policy. As they share same network, weights are adjusted on actor training
    actor = load_model('C:\\Users\\dev\\workstation\\python\\AkyolRecommenderSystem\\policy_model.h5')
    actor.summary()

    dict_embeddings = {}
    for i, item in enumerate(embeddings.get_embedding_vector()):
        str_item = str(item)
        assert (str_item not in dict_embeddings)
        dict_embeddings[str_item] = i

    ratings = []
    unknown = 0
    diversity = []

    for _ in range(rounds):
        for i in range(len(data_generator.test)):
            history_sample = list(data_generator.test[i].sample(history_length)['product_id'])
            product_recommendations = convert_state_to_product(actor, embeddings.embed(history_sample), number_actions,
                                                               embeddings, dict_embeddings)
            features = []
            for product in product_recommendations:
                l = list(data_generator.test[i].loc[data_generator.test[i]['product_id'] == product]['rating'])
                if len(l) == 0:
                    unknown += 1
                else:
                    ratings.append(l[0])

                features.append(
                    data_generator.data.loc[data_generator.data['product_id'] == product][product_columns].iloc[
                        0].tolist())

            # similarity = cosine_similarity(features)
            # upper_right = np.triu_indices(similarity.shape[0], k=1)
            # diversity.append(1 - np.mean(similarity[upper_right]))

    ratings = pd.DataFrame(ratings)

    test_rating, baseline_rating = (1 - ratings.mean()) * 100, (1 - data_generator.data.rating.mean()) * 100
    all_ratings = [test_rating, baseline_rating]
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ['DRL', 'Traditional methods']
    x = np.arange(len(labels))
    results = ax.bar(x, all_ratings, width=0.5)
    ax.set_ylabel('Rate%', fontsize=15)
    ax.set_title('Skip rate', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    plt.show()


def convert_state_to_product(actor_policy, state, number_actions, embeddings, dict_embeddings):
    state = state[np.newaxis, :]
    return [dict_embeddings[str(action)] for action in
            recommendations(actor_policy, state, number_actions, embeddings).reshape(
                number_actions, embeddings.size())]
