# Akyol Recommendation System

**Asia Pacific University of Technology & Innovation**  
*Final Year Project: Enhancement of Akyol Recommendation System into Dynamic Process using Deep Reinforcement Learning with Actor-Critic Approach*

## Overview

This project implements a dynamic recommendation system using Deep Reinforcement Learning (DRL) with an Actor-Critic approach. The system learns optimal recommendation policies by interacting with a simulated environment, providing personalized product recommendations based on user behavior patterns.

## Architecture

### Core Components

- **Actor-Critic Network**: Dual neural network architecture for policy learning
- **Environment Simulation**: Reward-based interaction system
- **Embedding Generator**: Product representation learning
- **Replay Memory**: Experience buffer for stable training

### Key Features

- Dynamic policy adaptation through reinforcement learning
- Product embedding generation using neural networks
- Cosine similarity-based reward calculation
- Experience replay for improved learning stability
- Real-time recommendation generation

## Installation

```bash
pip install tensorflow keras numpy pandas matplotlib scikit-learn
```

## Dataset Structure

```
dataset/
├── customer_dataset.csv    # User activity data
├── product_dataset.csv     # Product features
├── embeddings.csv         # Pre-trained embeddings
├── train_set.csv          # Training data
└── test_set.csv           # Testing data
```

## Usage

### Training

```python
from train import train_agent

train_agent(
    user_activity_file='dataset/customer_dataset.csv',
    product_file='dataset/product_dataset.csv',
    train_set_file='dataset/train_set.csv',
    test_set_file='dataset/test_set.csv',
    embedding_file='dataset/embeddings.csv',
    alpha=0.00001,
    beta=0.00005,
    gamma=0.99,
    episodes=50,
    rounds=10
)
```

### Testing

```python
from test import test_model

test_model(
    dataset='dataset/customer_dataset.csv',
    product_features='dataset/product_dataset.csv',
    embeddings_file='dataset/embeddings.csv',
    product_columns=['product_name', 'category_name', 'category_id']
)
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `HISTORY_LENGTH` | 5 | User history sequence length |
| `NUMBER_ACTIONS` | 5 | Recommendations per interaction |
| `ALPHA` | 0.00001 | Actor learning rate |
| `BETA` | 0.00005 | Critic learning rate |
| `GAMMA` | 0.99 | Discount factor |
| `EPISODES` | 50 | Training episodes |
| `BATCH_SIZE` | 6 | Mini-batch size |

## Model Architecture

### Actor Network
- Input: User state embeddings
- Hidden: 1024 → 512 neurons (ReLU)
- Output: Action probabilities (Softmax)
- Loss: Custom policy gradient

### Critic Network
- Input: User state embeddings
- Hidden: 1024 → 512 neurons (ReLU)
- Output: State value estimation
- Loss: Mean Squared Error

## Results

The system demonstrates improved recommendation accuracy compared to traditional collaborative filtering methods, with dynamic adaptation to user preferences through continuous learning.

## Files Description

- `main.py` - Entry point and configuration
- `actor_critic.py` - Actor-Critic agent implementation
- `environment.py` - Recommendation environment simulation
- `embedding.py` - Product embedding generation
- `train.py` - Training pipeline
- `test.py` - Model evaluation
- `my_utils.py` - Utility functions and data processing
- `my_enums.py` - Enumeration definitions

## Future Enhancements

- Multi-agent recommendation systems
- Real-time online learning
- Advanced reward mechanisms
- Integration with production systems

---

*Developed as part of Final Year Project at Asia Pacific University of Technology & Innovation*