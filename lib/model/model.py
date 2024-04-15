import torch
import torch.nn as nn
from torch.nn import functional as F
from lib.variables import num_embed_dimensions, block_size, device, head_size, number_of_heads, block_count, feed_forward_multiplier, dropout

class Head(nn.Module):
    """
    A single head of the self-attention mechanism. This is the "communication" layer for tokens.
    """
    def __init__(self, head_size):
        super().__init__()
        # Placeholders for query, key, value
        self.key = nn.Linear(num_embed_dimensions, head_size, bias=False)
        self.query = nn.Linear(num_embed_dimensions, head_size, bias=False)
        self.value = nn.Linear(num_embed_dimensions, head_size, bias=False)
        # Register lower triangular matrix parameter (kinda deploys it like a variable)
        self.register_buffer('tril',torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, embedding):
        """
        Right now this just averages, there could be better math had here
        """
        B, T, C = embedding.shape # (Batch, Time, Channel)
        key_matrix = self.key(embedding) # (Batch, Time, HeadSize)
        query_matrix = self.query(embedding) # (Batch, Time, HeadSize)
        # Compute attentino scores (AKA: Affinities)
        weights = query_matrix @ key_matrix.transpose(-2,-1) * C**-0.5 # (Batch, Time, HeadSize) * (Batch, HeadSize, Time) == (Batch, Time, Time)
        # Normalize the weights
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        # Perform weighted aggregation of the values
        values_matrix = self.value(embedding)
        probability_output = weights @ values_matrix # (Batch, Time, Time) * (Batch, Time, Channel) == (Batch, Time, Channel)
        return probability_output
    
class MultiHeadAttention(nn.Module):
    """
    Multiple Head implemenation of Head
    """
    def __init__(self, number_of_heads=number_of_heads, head_size=head_size, num_embed_dimensions=num_embed_dimensions):
        super().__init__()
        self.heads = nn.ModuleList(Head(head_size=head_size) for _ in range(number_of_heads))
        self.projection = nn.Linear(num_embed_dimensions, num_embed_dimensions)
        self.dropout = nn.Dropout(dropout)

    def forward(self, embedding):
        """
        Run in parellel and concatenate to the "Channel" dimension
        """
        output = torch.cat([head(embedding) for head in self.heads], dim=-1)
        output = self.dropout(self.projection(output))
        return output

class FeedForward(nn.Module):
    """
    A simple linear layer followed by a non-linearity.
    All tokens do this independently, this is the "think" layer.
    Self attention is the "communication" layer, this is to process and realize importance
    """
    def __init__(self, num_embed_dimensions=num_embed_dimensions):
        super().__init__()
        self.net = nn.Sequential(
            # In SA paper, the feed-forward network has a multiplier
            nn.Linear(num_embed_dimensions, num_embed_dimensions * feed_forward_multiplier),
            # Rectified Linear Unit - Returns 0 if input is negative, but for positive returns value back. 
            nn.ReLU(),
            # This is the projection layer for optimization, remultiply by feed-forward network multiplier
            nn.Linear(num_embed_dimensions * feed_forward_multiplier, num_embed_dimensions),
            # Dropout layer to reduce overfitting, it reduces complex co-adaptation of training data
            nn.Dropout(dropout)
        )

    def forward(self, attention_output):
        return self.net(attention_output)
    
class Block(nn.Module):
    """
    This wraps the self-attention and feed-forward modules how they are in the official transformer architecture
    """
    def __init__(self, num_embed_dimensions=num_embed_dimensions, number_of_heads=number_of_heads, head_size=head_size):
        super().__init__()
        self.self_attention = MultiHeadAttention(number_of_heads=number_of_heads, head_size=head_size)
        self.feed_forward = FeedForward(num_embed_dimensions=num_embed_dimensions)
        # Layer norms return Gaussian std distribution bound numbers (1st degree)
        self.layer_norm_one = nn.LayerNorm(num_embed_dimensions)
        self.layer_norm_two = nn.LayerNorm(num_embed_dimensions)

    def forward(self, incoming_token_embeddings):
        # By using addition here, we're optimizing. Use same variable name for memory management
        # Feed to the self-attention head, let tokens talk to eachother
        x = incoming_token_embeddings + self.self_attention(self.layer_norm_one(incoming_token_embeddings))
        # Pass to feed-forward layer, process importance
        x = x + self.feed_forward(self.layer_norm_two(x))
        return x
    

class LLM(nn.Module):
    """
    Entire model
    """
    def __init__(self, vocab_size, num_embed_dimensions=num_embed_dimensions):
        """
        Constructor needs to create token embedding table. Each input accesses it's index per the encode/decode
        IE: token 25 will access row 25 of this embedding table
        """
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size,num_embed_dimensions)
        # Get position of embeddings as well
        self.position_embedding_table = nn.Embedding(block_size, num_embed_dimensions)
        # Create individual blocks
        layer_modules = []
        for _ in range(block_count):
            layer_modules.append(Block(num_embed_dimensions=num_embed_dimensions, number_of_heads=number_of_heads))
        # Add in a normalization layer for the block outputs before final linear layer
        layer_modules.append(nn.LayerNorm(num_embed_dimensions))
        # Spread into sequential neural network
        self.blocks = nn.Sequential(*layer_modules)
        # Instantiate linear layer for output
        self.language_model_head = nn.Linear(num_embed_dimensions, vocab_size)
    
    def forward(self, idx, targets=None):
        """
        Batch by Time by Channel
        idx and targets are both (Batch, Time) tensor of integers
        """
        B, T = idx.shape

        token_embeddings = self.token_embedding_table(idx) # Output is (Batch, Time, Channel)
        position_embedding = self.position_embedding_table(torch.arange(T, device=device)) # Integers 0 to Time-1, shape (Time, Channel)
        # Add token/position embedding. Batch will get broadcasted across missing tensor shape
        token_position_embedding = token_embeddings+position_embedding # This now has token identity and where they occurr
        # Feed to block
        block_output = self.blocks(token_position_embedding)

        # Get clean predictions
        logits = self.language_model_head(block_output) # Output is (Batch, Time, Vocab Size)

        # Handling for targetless forwards
        if targets is None:
            loss = None
        else:
            # Reshape to pass to cross-entropy torch module (They're expected Batch, Channel, Time shape)
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            # Measure quality of prediction w/ cross entropy
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        """
        This runtime constantly concats IDX with the predicted word, providing a streamed output

        Food for thought on `temperature`:
        temperature = 0.7  # Lower for less randomness
        soft_logits = logits / temperature
        probs = F.softmax(soft_logits, dim=-1)
        """
        # IDX here is (Batch, Time) array of indexes in the current context
        for _ in range(max_new_tokens):
            # Remove anything beyond last block_size token, make sure we never pass anything bigger than block_size elements
            idx_conditional = idx[:,-block_size:]
            # Get predictions
            logits, loss = self(idx_conditional)
            # Focus only on the last time step
            logits = logits[:, -1, :] # This becomes (Batch, Channel)
            # Apply softmax to get the probabilities
            probs = F.softmax(logits, dim=-1) # (Batch, Channel) probabilities
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (Batch, 1)
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (Batch, Time+1)
        return idx







