import codecs
def parse_data(path:str):
    with codecs.open(path, 'r', encoding='utf-8', errors='ignore') as fdata:
        data = [ r"{}".format(i.rstrip()) for i in list(fdata)]
    return data