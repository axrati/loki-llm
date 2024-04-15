import os
import torch
import json
from lib.variables import train_ratio, device


def get_batch(split:str, train_data, test_data, block_size, batch_size):
    """
    Get a small batch of data representing "inputs" and "targets"
    -- Abstracted for train vs test, block_size & batch_size
    """
    data = train_data if split=="train" else test_data
    # Get random, viable offset indexes to acces in data
    ix = torch.randint(len(data)-block_size, (batch_size,))
    # Get "inputs" of those indexes
    x = torch.stack([data[i:i+block_size] for i in ix])
    # Get the "targets" of those indexes (+1 for next embedding)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    # Move it to device (in case of GPU)
    x,y = x.to(device), y.to(device)
    return x,y


def get_password_batch(split:str, train_data, test_data, block_size, batch_size):
    """
    Get a small batch of data representing "inputs" and "targets"
    -- Abstracted for train vs test, block_size & batch_size
    """
    data = train_data if split=="train" else test_data
    # Get random, viable offset indexes to acces in data
    ix = torch.randint(len(data)-block_size, (batch_size,))
    # Get "inputs" of those indexes
    x = torch.stack([data[i:i+block_size] for i in ix])
    # Get the "targets" of those indexes (+1 for next embedding)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    # Move it to device (in case of GPU)
    x,y = x.to(device), y.to(device)
    return x,y



def split_data(data):
    """
    This in general needs to be made more complex
    """
    capture_rate = int(train_ratio*len(data))
    train_data = data[:capture_rate]
    test_data = data[capture_rate:]
    return train_data, test_data

def lunq(arr:list):
    """
    Returns the unique values in a list, as a list
    """
    unq = []
    for i in arr:
        if i not in unq:
            unq.append(i)
    return unq

def get_model_versions():
    """
    Requires a model exists in the model_pulls directory
    """
    check_path = f"""{os.getcwd()}/model_pulls"""
    readable_models = os.listdir(check_path)
    time_splits = [value.split("___")[1].split(":")[0] for value in readable_models]
    unq_splits = lunq(time_splits)
    return unq_splits

def load_previous_model(export_date):
    """
    Require the following variables to be defined globally to overwrite:
    `model`
    `optimizer`
    `encode`
    `decode`
    """
    file_bases = {"model":"model_export___", "optimizer":"optimizer_export___", "int_map":"int_map___", "string_map":"string_map___"}
    global model
    global optimizer
    # Load model in
    with open(f"model_pulls/{file_bases['model']}{export_date}.pt","rb") as mf:
        model=torch.load(mf)
    # Encoder/Decoders
    with open(f"model_pulls/{file_bases['int_map']}{export_date}.pt","rb") as intf:
        int_map=json.load(intf)
    with open(f"model_pulls/{file_bases['string_map']}{export_date}.pt","rb") as stf:
        string_map=json.load(stf)
    # Tokenizer
    global encode
    global decode
    encode = lambda input_string: [string_map[c] for c in input_string]
    decode = lambda list_of_ints: ''.join(int_map[i] for i in list_of_ints)