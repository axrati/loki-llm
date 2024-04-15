import random
import torch

def newline_trainer(runtime):
    """
    The purpose of this function is to emphasize prediction of newline characters.

    To do this, it will query for all the instances of newlines, and make sure training "answer" is newline.
    """
    #1) Get newline encoding
    enc = runtime.encode(["\n"])[0]
    enc_idxs = []
    for i in range(len(runtime.train_data)):
        ix = runtime.train_data[i]
        if ix == enc and i!=0 and i<len(runtime.train_data)-1000:
            enc_idxs.append(i)
    # 25 min here to mimic very long password (24 in max in dataset)
    length_variability = [25, 50, 100, 150, 200, 250, 500, 600, 750, 850, 1000]
    rand_idxs = []
    for i in range(runtime.batch_size):
        rand_idxs.append(random.choice(enc_idxs))
    batch_len = random.choice(length_variability)
    x = torch.stack([runtime.train_data[i-1:batch_len-1] for i in rand_idxs])
    y = torch.stack([runtime.train_data[i:batch_len] for i in rand_idxs])
    x,y = x.to(runtime.device), y.to(runtime.device)
    return x,y