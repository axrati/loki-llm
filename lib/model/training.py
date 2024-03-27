from lib.variables import max_iters, eval_iters, eval_interval, block_size, batch_size
from lib.model.loaders import get_batch
from lib.model.loss import estimate_loss
import math
import datetime

def train_loop(runtime, max_iters=max_iters, eval_iters=eval_iters, eval_interval=eval_interval):
    """
    Actual training loop of the model
    """
    for iter in range(max_iters):
        # 1) Pull some batch data for this iteration
        xb,yb = get_batch("train", runtime.train_data, runtime.test_data, block_size, batch_size)
        # 2) Evaluate loss
        logits, loss = runtime.model(xb,yb)
        # 3) Zero out gradients (to ensure prior loop grads are erased)
        runtime.optimizer.zero_grad(set_to_none=True)
        # 4) Store the gradient change from this loop
        loss.backward()
        # 5) Change the tensor values per the gradient change
        runtime.optimizer.step()
        # 6) If this is a check iteration,validate loss of training session
        if iter % eval_interval == 0:
            losses = estimate_loss(runtime.model, runtime.train_data, runtime.test_data)
            print(f"""Step {iter}/{max_iters}: Train loss: {losses['train']:.4f} | Test loss: {losses['test']:.4f} | Overfitting: True""", end="\r")


def train_time(runtime, time_category, time_value, eval_interval=eval_interval):
    if time_category not in ['minutes','hours','days']:
        raise Exception(f"{time_category} is not a supported time category. Please use `minutes`, `hours`, or `days`")
    if time_value <1:
        raise Exception("Please use a time value that is greater than or equal to 1")
    current_time = datetime.datetime.now()
    if time_category == "minutes":
        time_change = datetime.timedelta(minutes=time_value)
    elif time_category == "hours":
        time_change = datetime.timedelta(hours=time_value)
    elif time_category == "days":
        time_change = datetime.timedelta(days=time_value)
    # Set benchmark for ending time
    ending_time = current_time+time_change

    # Setup interval for checking
    self_interval = 0
    while datetime.datetime.now()<ending_time:
        self_interval+=1
        # 1) Pull some batch data for this iteration
        xb,yb = get_batch("train", runtime.train_data, runtime.test_data, block_size, batch_size)
        # 2) Evaluate loss
        logits, loss = runtime.model(xb,yb)
        # 3) Zero out gradients (to ensure prior loop grads are erased)
        runtime.optimizer.zero_grad(set_to_none=True)
        # 4) Store the gradient change from this loop
        loss.backward()
        # 5) Change the tensor values per the gradient change
        runtime.optimizer.step()
        # 6) If this is a check iteration,validate loss of training session
        if self_interval % eval_interval == 0:
            losses = estimate_loss(runtime.model, runtime.train_data, runtime.test_data)
            remaining_time = ending_time-datetime.datetime.now()
            print(f"""Step {self_interval} ({math.floor(remaining_time.seconds/60)} min, {remaining_time.seconds%60} sec remaining)... Train loss: {losses['train']:.4f} | Test loss: {losses['test']:.4f} | Overfitting: True""", end="\r")