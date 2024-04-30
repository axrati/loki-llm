from lib.variables import device
import torch

def ask(runtime):
    runtime.model.eval()
    ask_input = input("Enter model input: ")
    number_of_tokens = 100
    while True:
        number_of_tokens = input("Enter number of tokens to generate (#): ")
        try:
            number_of_tokens = int(number_of_tokens)
            if number_of_tokens > 0:
                break
        except:
            print("Provide a valid positive integer.")
    temp = 1
    while True:
        temp = input("Enter a temperature greater than 0 (enter for normal): ")
        if temp == "":
            temp = 1
            break
        try:
            temp = float(temp)
            if temp > 0:
                break
        except:
            print("Provide a valid positive integer.")
    raw_input = runtime.encode(ask_input)
    context_placeholder = torch.zeros((1,len(raw_input)), dtype=torch.long, device=device)
    for i in range(len(raw_input)):
        context_placeholder[0][i]=raw_input[i]
    try:
        model_output = runtime.decode(runtime.model.generate(context_placeholder, max_new_tokens=number_of_tokens, temp=temp)[0].tolist())
        print(model_output)
        runtime.model.train()
    except Exception as e:
        print("Model ask failed:")
        print(e)
        runtime.model.train()