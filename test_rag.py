
from rag_pipeline import ask_question


question = input("Enter your question: ")

result = ask_question(question)


print("\nAI ANSWER:")
print(result["answer"])


print("\nRETRIEVED SOURCES:")

for source in result["sources"]:

    print("\nFile:", source["source"])
    print("Page:", source["page"])
    print("Content:", source["content"][:200])
