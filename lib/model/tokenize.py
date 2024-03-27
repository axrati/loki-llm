"""
This may need more complex for different projects
"""

def generate_tokenizers(chars):
    """
    Given a unique input of characters, return an encoder/decoder function for INT/STR
    """
    string_to_int = {ch:i for i,ch in enumerate(chars)}
    int_to_string = {i:ch for i,ch in enumerate(chars)}
    # Create functions to access these
    def encode(input_values, value=False):
        if value:
            return string_to_int
        return [string_to_int[c] for c in input_values]
    def decode(input_values, value=False):
        if value:
            return int_to_string
        return ''.join(int_to_string[i] for i in input_values)
    # encode = lambda input_string: [string_to_int[c] for c in input_string]
    # decode = lambda list_of_ints: ''.join(int_to_string[i] for i in list_of_ints)
    return encode, decode