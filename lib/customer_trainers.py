import random
import torch

def newline_trainer(runtime):
    """
    The purpose of this function is to emphasize prediction of newline characters.

    To do this, it will query for all the instances of newlines, and make sure training "answer" is newline.
    """
    # 25 min here to mimic very long password (24 in max in dataset)
    # length_variability = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    # length_variability = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]
    # batch_len = random.choice(length_variability)
    batch_len=1200

    #1) Get newline encoding
    enc = runtime.encode(["\n"])[0]
    enc_idxs = []
    for i in range(len(runtime.train_data)):
        ix = runtime.train_data[i]
        if ix == enc and i>=batch_len+1 and i<len(runtime.train_data)-batch_len+1:
            enc_idxs.append(i)
    rand_idxs = []
    for i in range(runtime.batch_size):
        rand_idxs.append(random.choice(enc_idxs))
#     ERROR = """
#     x = torch.stack([runtime.train_data[i-1:batch_len-1] for i in rand_idxs])
#     RuntimeError: stack expects each tensor to be equal size, but got [0] at entry 0 and [65] at entry 3
#     """
    x = torch.stack([runtime.train_data[i-1:batch_len-1] for i in rand_idxs])
    y = torch.stack([runtime.train_data[i:batch_len] for i in rand_idxs])
    x,y = x.to(runtime.device), y.to(runtime.device)
    return x,y