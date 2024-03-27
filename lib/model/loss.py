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