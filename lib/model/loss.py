import torch
from lib.variables import eval_iters, block_size, batch_size
from lib.model.loaders import get_batch

# Create loss estimator - purely for checking, not updating
# torch.no_grad() is a storage efficiency, it tells the compiler it will not need to back propogate this data
@torch.no_grad()
def estimate_loss(model, train_data, test_data):
    """
    Average out losses from both splits
    """
    out = {}
    # Set model to evaluation mode
    model.eval()
    for split in ['train','test']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, train_data, test_data, block_size, batch_size)
            logits, loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    # Set model back to train
    model.train()
    return out




import torch.nn.functional as F

def entropy(logits):
    p = F.softmax(logits, dim=1)  # Convert logits to probabilities
    log_p = F.log_softmax(logits, dim=1)
    entropy = -torch.sum(p * log_p, dim=1)  # Element-wise multiplication and sum
    return entropy.mean()  # Return the mean entropy over the batch

def custom_loss_function(logits, targets, beta=.1):
    # Standard cross-entropy loss
    ce_loss = F.cross_entropy(logits, targets)

    # Calculate entropy of the predictions
    ent = entropy(logits)

    # Total loss: cross-entropy minus beta times the entropy
    # The beta parameter controls the strength of the entropy regularization
    total_loss = ce_loss - beta * ent

    return total_loss