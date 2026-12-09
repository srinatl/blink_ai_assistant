from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()



if __name__ == '__main__':

    response = client.responses.create(
        model="gpt-5-mini",
        input="הסבר בקצרה מהי מניה."
    )

    print(response.output_text)