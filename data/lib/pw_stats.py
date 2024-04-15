import string

def stats(pw:str):
    """
    Derive information about password. Today, embedding is commented. We'll consider running this over a long period of time for OpenAI or pulling down our own embedding model.
    value (text) | length (int) | unq (int) | embedding (vector [3072]) | lower_case (int) | upper_case (int) | special_case (int) | number_case (int) | unq_lower_case (int) | unq_upper_case (int) | unq_special_case (int) | unq_number_case (int)
    """
    # Formalize data structure
    EMBED_LEN = 3072
    embedding = [0.123 for i in range(EMBED_LEN)]
    lowercase = list(string.ascii_lowercase)
    uppercase = list(string.ascii_uppercase)
    specialcase  = list(string.punctuation)
    numbercase = [str(i) for i in range(10)]
    pw_list = list(pw)
    lower_count=0
    upper_count=0
    special_count=0
    number_count = 0
    unq_lower_count = 0
    unq_upper_count = 0
    unq_special_count = 0
    unq_number_count = 0
    unq = set(pw_list)
    unq_count=len(unq)
    pw_len = len(pw)
    for c in pw_list:
        if c in lowercase:
            lower_count+=1
        elif c in uppercase:
            upper_count+=1
        elif c in numbercase:
            number_count+=1
        else:
            special_count+=1
    for c in unq:
        if c in lowercase:
            unq_lower_count+=1
        elif c in uppercase:
            unq_upper_count+=1
        elif c in numbercase:
            unq_number_count+=1
        else:
            unq_special_count+=1
        
    
    return {
            "value":pw,
            "length":pw_len,
            "unq":unq_count,
            "embedding":embedding,
            "lower_case":lower_count,
            "upper_case":upper_count,
            "special_case":special_count,
            "number_case":number_count,
            "unq_lower_case":unq_lower_count,
            "unq_upper_case":unq_upper_count,
            "unq_special_case":unq_special_count,
            "unq_number_case":unq_number_count
            }