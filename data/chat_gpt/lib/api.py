"""
Caller for the API
"""

from typing import Literal
import requests
import time

def call_gpt(sys_prompt, user_prompt, gpt:Literal["gpt-4.0-turbo","gpt-4","gpt-4-32k",'text-davinci-003']="gpt-4"):
    """
    It appears turbo is uncallable at the moment?
    """
    # Your OpenAI API key
    api_key = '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'

    # The URL endpoint for the GPT-4 model
    url = "https://api.openai.com/v1/chat/completions"

    # The headers to include in the request
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # The JSON data to send in the request
    payload = {
        "model": gpt,
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": user_prompt}]
    }

    try:
        # Sending the POST request
        response = requests.post(url, headers=headers, json=payload)
        # Checking if the request was successful
        if response.status_code == 200:
            # Print the generated response from the model
            return response.json()['choices'][0]['message']['content']
        else:
            # Print the error message if the request failed
            print(f"Failed to fetch response: {response.status_code} {response.text}")
            time.sleep(3)
            return call_gpt(sys_prompt,user_prompt)
    except Exception as e:
        print(f"Failed to POST: {str(e)}")
        time.sleep(3)
        return call_gpt(sys_prompt,user_prompt,gpt)

