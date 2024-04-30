import os
import datetime
import torch
import json
import inspect

def export_model(runtime):
    """
    Encoder/Decoders here are hashmaps, so we can
    """
    # 1) Make sure `saved` exists
    path = "saved"
    main_path_exists = os.path.exists(path)
    if not main_path_exists:
        os.makedirs(path)
    # 2) Make room for new model
    time_str = str(datetime.datetime.now())[0:19].replace(" ","__").replace(":","-")
    new_dir = os.path.join(path,time_str)
    new_path_exists = os.path.exists(new_dir)
    if not new_path_exists:
        os.makedirs(new_dir)

    # Save model
    torch.save(runtime.model,os.path.join(new_dir,"model.pt"))
    # Save optimizer
    torch.save(runtime.optimizer,os.path.join(new_dir,"optimizer.pt"))
    # Save scheduler
    torch.save(runtime.scheduler,os.path.join(new_dir,"scheduler.pt"))
    # Save Encoder/Decoder
    with open(os.path.join(new_dir,"encoder.json"),"w") as encoder_write:
        encoder_write.write(json.dumps(runtime.encode([],value=True)))
    with open(os.path.join(new_dir,"decoder.json"),"w") as decoder_write:
        decoder_write.write(json.dumps(runtime.decode([],value=True)))
    print(f"Successfully saved model to {new_dir}")
    return False


def model_path_ui():
    dirs = [directory for directory in os.listdir("saved") if os.path.isdir(os.path.join("saved",directory))]
    if len(dirs)<1:
        return False
    print("_____")
    dirs.sort(reverse=True)
    for i in dirs:
        print(i)
    choice = 0
    while True:
        choice = input("Enter number for model to load (#): ")
        try:
            choice = int(choice)
            if choice <= len(dirs)-1 and choice >=0:
                break
        except:
            print(f"Please provide a valid number between {0} and {len(dirs)-1}")
    return os.path.join("saved",dirs[choice])

def import_model(runtime, path):
    """
    Safety considerations to be had here, but global overrides are tough when someone has odd var names
    """
    # Read in the appropriate data (m,o,e,d)
    runtime.model = torch.load(os.path.join(path,"model.pt"))
    runtime.optimizer = torch.load(os.path.join(path,"optimizer.pt"))
    runtime.scheduler = torch.load(os.path.join(path,"scheduler.pt"))
    with open(os.path.join(path,"encoder.json"),'rb') as encoder_data:
        edata = json.load(encoder_data)
    with open(os.path.join(path,"decoder.json"),'rb') as decoder_data:
        ddata = json.load(decoder_data)
    def e(input_values, value=False):
        if value:
            return edata
        return [edata[c] for c in input_values]
    def d(input_values, value=False):
        if value:
            return ddata
        return ''.join(ddata[i] for i in input_values)
    runtime.encode=e
    runtime.decode=d
    return False
            