import os
from lib.interactive.linter import lint
from lib.interactive.training_input import training_ui, training_exec
from lib.interactive.exit import exit_process
from lib.interactive.import_export import import_model, export_model, model_path_ui
from lib.interactive.ask import ask
from lib.model.tokenize import generate_tokenizers
from lib.model.loaders import split_data
from lib.model.model import LLM
from lib.variables import learning_rate
import torch

from lib.variables import eval_interval, eval_iters

class Runtime:
    def __init__(self,data,characters):
        # Save raw data
        self.raw_data = data
        # Create encoder/decoder and vocab size
        self.vocab_size = len(characters)
        # Encoder/Decoder
        encode, decode = generate_tokenizers(characters)
        self.encode = encode
        self.decode = decode
        # Save processed data
        self.data = torch.tensor(self.encode(data), dtype=torch.long)
        # Create model
        self.model = LLM(vocab_size=self.vocab_size)
        # Create optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        # Create train/test
        train, test = split_data(self.data)
        self.train_data = train
        self.test_data = test

    def train_test_split(self, train, test):
        """
        For changing train/test data to different sets
        """
        self.train_data = train
        self.test_data = test

    def run(self,ui):
        """
        Main interaction platform
        """
        if not lint(ui):
            return False
        elif ui=="clear":
            os.system('clear||cls')
        elif ui=="exit":
            exit_process()
        elif ui=="train":
            train_config = training_ui()
            training_exec(train_config,self,eval_iters,eval_interval)
        elif ui=="save":
            export_model(self)
        elif ui=="load":
            path = model_path_ui()
            if path:
                import_model(self,path)
            else:
                print("No saved models exist in the saved/ folder.")
        elif ui=="ask":
            ask(self)
        elif ui=="test":
            print(str(self.encode([],value=True)))
