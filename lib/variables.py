import torch
"""
GPT suggestions:

Embedding Dimensions: 1024
Head Size: 64
Number of Heads: 16
Block Size: 1024
Batch Size: 8
Learning Rate: 2e-4
Block count: 6 | 12
"""




# Training vs test ratio
train_ratio = 0.8

# NOTE: It may be best practice to have batch_size/block_size == 4
# Block size (context length)
block_size = 1024 # will always be n+1 because it represents all possibilities
# Batch size (num of async processes)
batch_size = 8
# Learning rate (for larger networks use 3e-4, for smaller 1e-3 is fine)
learning_rate = 2e-4

# Evauluation iterations (how many iterations when chekcing for loss)
eval_iters = 50
# Evaluation Intervals (how many iteration when evaluating for loss)
eval_interval = 10
# Maximum Training loops
max_iters=100

# Add GPU ability
device = 'cuda' if torch.cuda.is_available() else 'cpu'



# The below parameters need to be divisible evenly by eachother
# For example with embedding_dimensions = 32
# Head size can be 8 and number_of_heads can be 4
#
# In summary = head_size * number_of_heads = embedding_dimensions
# SA paper has 512 embedding dimensions with 8 heads (64 head_size)

# Number of embedding dimensions
num_embed_dimensions = 1024 # 32 , 2048
# Head Size
head_size = 64 # 128
# Number of heads
number_of_heads = 16 # 32

# Number of Transformer blocks to initiate
block_count = 12

# Feed forward mulitpilier (SA paper had 4)
feed_forward_multiplier = 4

# Dropout - selects a subset of neurons to shut down when passing data through
# Forces submets to be trained on, when deploying full model its now the ensemble of those subnets
# Its a regularization technique. In SA paper, they use .1 for the large model and .3 for the small model
dropout = .5