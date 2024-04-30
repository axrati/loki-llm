import os
from lib.interactive.linter import lint
from lib.interactive.training_input import training_ui, training_exec
from lib.interactive.exit import exit_process
from lib.interactive.import_export import import_model, export_model, model_path_ui
from lib.interactive.ask import ask
from lib.model.tokenize import generate_tokenizers
from lib.model.loaders import split_data
from lib.model.model import LLM
from lib.variables import learning_rate, device, batch_size
import torch

from lib.variables import eval_interval, eval_iters

class Runtime:
    """
    This runtime manages running/training the model
    
    """
    def __init__(self,data,characters):
        # Model vars
        self.batch_size = batch_size
        self.device = device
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
        self.model.to(device)
        # Create optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        # ExponentialLR scheduler. 
        # reduces the learning rate of each parameter group by multiplying it by a factor of gamma each epoch
        # Generally between .9 (fast decay), and .99 (slow decay)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.999)
        # Create train/test
        train, test = split_data(self.data)
        self.train_data = train
        self.test_data = test
        # Add custom training data loops (1st usecase is emphasize \n characters)
        # These will have the following schema {name, interval, function}
        # where interval is the % for training loop usage, and function that takes in the Runtime class instance (it must return N x BATCH_SIZE)
        self.custom_trainers = []
    
    def register_custom_trainer(self,config):
        try:
            if sorted(list(config.keys())) == ['function','interval','name']:
                self.custom_trainers.append(config)
            else:
                print(f"Customer trainer not added, invalid config values of: {str(sorted(list(config.keys())))}")
        except:
            print("Customer trainer not added - requires a dict object with ['function','interval','name'] keys")
    
    def parameters(self):
        count = 0
        for parameter in self.model.parameters():
            count += 1
        print(count)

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
