import torch
from lib.model.loaders import split_data
from lib.variables import learning_rate, device
from lib.model.tokenize import generate_tokenizers
from lib.model.model import LLM
from lib.model.loaders import get_batch
from lib.runtime import Runtime
from lib.customer_trainers import newline_trainer
from lib.variables import block_size, batch_size
from lib.database.db import db
import random


print("Starting model...")

# Randomized seed
torch.manual_seed(69420)

print("Generating tokenizers...")
# Read in viable characters
with open("lib/data/characters.txt","r", encoding="utf-8") as f:
    chars = f.read()
chars = list(set(chars))



print("Preprocessing...")
try:
    print("---> Connecting DB...")
    conn = db("localhost","postgres","password")
except:
    raise Exception("Could not connect to local database, is docker running?")
print("---> Pulling passwords...")
pws = [i[0] for i in conn.dbq("SELECT distinct value from pure_pws")]
print("---> Shuffling passwords...")
random.shuffle(pws)
text = "\n".join(pws)


print("Loading model/optimizer...")
runtime = Runtime(text, chars)


# runtime.register_custom_trainer({"name":"newline_trainer","interval":10, "function":newline_trainer})


while True:
    user_input = input("Model CLI: ")
    runtime.run(user_input)