import sys

def exit_process():
    """
    Built to make sure that people dont exit without saving model settings
    """
    while True:
        reprompt = input("Are you sure? Any unsaved model progress will be lost. (y|n): ")
        if reprompt.lower() not in ['y','n']:
            print("Please answer with either `y` or `n`.")
        else:
            if reprompt.lower()=="y":
                sys.exit()
            else:
                return False