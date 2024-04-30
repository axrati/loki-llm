from lib.api import call_gpt
import datetime
import json


def output_filename(file_extension=".txt"):
    ts = datetime.datetime.now()
    return f"{ts.year}-{ts.month}-{ts.day}-{ts.hour}-{ts.min}-{ts.second}-{ts.microsecond}{file_extension}"

def parse_response(response):
    try:
        data = json.loads(response)
        pws = data[list(data.keys())[0]]
        return pws
    except Exception as e:
        print("Could not parse model response")
        print(str(e))
        return None


def gen(CURRENT_GENERATION = 250, GENERATION_LOOPS = 100):

    system_prompt = """You are a supercomputer that specializes in studying human behavior, psychology and patterns. 
    You study this information because your special capability is generating passwords that humans would most likely use.
    You have a very high threshold for the number of passwords you're able to generate.

    The password requirements are that it includes the use of both uppercase and lowercase letters, numbers, and special characters.

    Make sure that they are diverse, and cover a large amount of subject areas, interests, genders, cultures and other demographic psychographic areas.

    You can only response in JSON using the following format:
    {"passwords":["example1", "example2"]}"""

    user_prompt = f"Give me {CURRENT_GENERATION} passwords"
    data = []
    output_name = output_filename(".txt")
    f=open("output/"+output_name,"a")
    for i in range(GENERATION_LOOPS):
        print(f"Processing {i}/{GENERATION_LOOPS}...")
        response = None
        while not response:
            response = parse_response(call_gpt(system_prompt, user_prompt))
        for j in response:
            f.write(f"{j}\n")
    f.close()
    return True

