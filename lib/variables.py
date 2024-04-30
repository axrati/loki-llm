import torch
"""
WORKS WELL_____ 800 test
Context Window Length (block_size): 256
Batch Size: 32
Embedding Dimensions: 2048
Head Size: 256 
Number of Heads: 8
Number of Transformer Blocks: 8
Learning Rate: 5e-4


WORKS WELL____ 200 test
Context Window Length (block_size): 1200
Batch Size: 6
Embedding Dimensions: 4096
Head Size: 512 
Number of Heads: 8
Number of Transformer Blocks: 4
Learning Rate: 5e-4


WORKS WELL____ 300 test
Context Window Length (block_size): 500
Batch Size: 12
Embedding Dimensions: 2048
Head Size: 128
Number of Heads: 16
Number of Transformer Blocks: 12
Learning Rate: 1e-3
Scheudler = .999
~~~ Custom loop set to register 10
_____
"""




# Training vs test ratio
train_ratio = 0.8

# NOTE: It may be best practice to have batch_size/block_size == 4
# Block size (context length)
block_size = 256 # will always be n+1 because it represents all possibilities # 1024
# Batch size (num of async processes)
batch_size = 32   # 8
# Learning rate (for larger networks use 3e-4, for smaller 1e-3 is fine)
learning_rate = 5e-4

# Evauluation iterations (how many iterations when chekcing for loss)
eval_iters = 50
# Evaluation Intervals (how many iteration when evaluating for loss)
eval_interval = 5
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
num_embed_dimensions =  2048# 
# Head Size
head_size = 256 # 128 , 32
# Number of heads
number_of_heads = 8 # 32

# Number of Transformer blocks to initiate
block_count = 8

# Feed forward mulitpilier (SA paper had 4)
feed_forward_multiplier = 4

# Dropout - selects a subset of neurons to shut down when passing data through
# Forces submets to be trained on, when deploying full model its now the ensemble of those subnets
# Its a regularization technique. In SA paper, they use .1 for the large model and .3 for the small model
dropout = .3