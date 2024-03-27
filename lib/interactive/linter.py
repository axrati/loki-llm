def lint(ui):
    """
    Lints user input for validating correct commands
    """
    capabilities = ['train','ask', 'help','save','load', 'exit','test','clear']
    if ui =="":
        return False
    if ui not in capabilities:
        print(f"{ui} is an invalid command. Please use the `help` command for valid options")
        return False
    return True