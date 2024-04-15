import torch
from lib.model.loaders import split_data
from lib.variables import learning_rate, device
from lib.model.tokenize import generate_tokenizers
from lib.model.model import LLM
from lib.model.loaders import get_batch
from lib.runtime import Runtime
from lib.customer_trainers import newline_trainer

print("Starting model...")

# Randomized seed
torch.manual_seed(69420)

print("Generating tokenizers...")
# Read in training data
# with open("lib/data/training.txt","r", encoding="utf-8") as f:
#     text = f.read()
with open("data/chat_gpt/output/w_special_chars/2024-4-13-15-0001-01-01 00:00:00-18-624554.txt","r", encoding="utf-8") as f:
    text = f.read()
with open("data/chat_gpt/output/w_special_chars/2024-4-13-16-0001-01-01 00:00:00-21-728494.txt","r", encoding="utf-8") as f:
    text = text+f.read()
chars = list(set(text))
# Read in usable characters
# with open("lib/data/characters.txt","r", encoding="utf-8") as f:
#     chars = f.read()
chars = sorted(list(set(chars)))
print("Loading model/optimizer...")
runtime = Runtime(text, chars)

runtime.register_custom_trainer({"name":"newline_trainer","interval":8, "function":newline_trainer})


while True:
    user_input = input("Model CLI: ")
    runtime.run(user_input)