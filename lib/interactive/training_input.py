from lib.model.training import train_loop, train_time

def training_exec(config, runtime, eval_iters, eval_interval):
    """
    Execution function for training per the user's config
    """
    if config['type']=="loop":
        iterations = config['iterations']
        train_loop(runtime, iterations, eval_iters, eval_interval)
        print("")
        print("Training complete!")
        print("")
    elif config['type']=="time":
        time_category = config['time_category']
        time_value = config['time_value']
        train_time(runtime,time_category,time_value)
        print("")
        print("Training complete!")
        print("")

def training_ui():
    """
    Get the parameters needed for training input.

    Returns data in shape of either:\n
    `{"type":"loop", "iterations":100}`\n
    or\n
    `{"type":"time", "time_category":"minutes", "time_value":10}`
    """
    train_type = ""
    train_value = 1
    train_category = ""
    while True:
        train_type = input("Train by loop count or time? (loop|time): ")
        if train_type not in ['loop','time']:
            print(f"`{train_type}` is invalid. Please choose loop or time.")
        else:
            break
    if train_type=="loop":
        while True:
            train_value=input("Choose number of loops (#): ")
            try:
                train_value=int(train_value)
                if(train_value>0):
                    break
                else:
                    print("Please supply a valid positive integer.")
            except:
                print("Please supply a valid positive integer.")

        return {'type':'loop','iterations':train_value}
    elif train_type=="time":
        while True:
            train_category = input("Choose a time gradient to train by (minutes|hours|days): ")
            if train_category not in ['minutes','hours','days']:
                print("Please choose minutes, hours or days.")
            else:
                break
        while True:
            train_value=input(f"Choose number of {train_category}: ")
            try:
                train_value=int(train_value)
                if(train_value>0):
                    break
                else:
                    print("Please supply a valid positive integer.")
            except:
                print("Please supply a valid positive integer.")

        return {'type':'time',"time_category":train_category,'time_value':train_value}