import torch
from lib.model.loaders import split_data
from lib.variables import learning_rate, device
from lib.model.tokenize import generate_tokenizers
from lib.model.model import LLM
from lib.runtime import Runtime

print("Starting model...")

# Randomized seed
torch.manual_seed(69420)

print("Generating tokenizers...")
# Read in training data
with open("lib/data/training.txt","r", encoding="utf-8") as f:
    text = f.read()
# Read in usable characters
with open("lib/data/characters.txt","r", encoding="utf-8") as f:
    chars = f.read()
chars = sorted(list(set(chars)))
print("Loading model/optimizer...")
runtime = Runtime(text, chars)


while True:
    user_input = input("Model CLI: ")
    runtime.run(user_input)