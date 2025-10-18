from train import train_agent
from test import test_model

HISTORY_LENGTH = 5
NUMBER_ACTIONS = 5
TRAIN_RATIO = 0.7
SEED = 32
ALPHA = 0.00001
BETA = 0.00005
GAMMA = 0.99
EPISODES = 50
ROUNDS = 10
BUFFER_SIZE = 10000
BATCH_SIZE = 6
GENERATE_EMBEDDINGS = False
TRAIN_SET_FILE = 'dataset/train_set.csv'
TEST_SET_FILE = 'dataset/test_set.csv'
PRODUCT_FILE = 'dataset/product_dataset.csv'
CUSTOMER_ACTIVITY_FILE = 'dataset/customer_dataset.csv'
EMBEDDING_FILE = 'dataset/embeddings.csv'

PRODUCT_FEATURE_COLUMNS = ['product_name', 'category_name', 'category_id']

if __name__ == '__main__':
    # train_agent(CUSTOMER_ACTIVITY_FILE, PRODUCT_FILE, TRAIN_SET_FILE, TEST_SET_FILE, EMBEDDING_FILE, ALPHA, BETA, GAMMA,
    #             EPISODES, ROUNDS)
    test_model(CUSTOMER_ACTIVITY_FILE, PRODUCT_FILE, EMBEDDING_FILE, PRODUCT_FEATURE_COLUMNS)
