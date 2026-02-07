
from transformers import pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import HuggingFacePipeline

pipe = pipeline("text-generation", model="distilgpt2", max_new_tokens=40)
llm = HuggingFacePipeline(pipeline=pipe)

prompt = PromptTemplate.from_template("Explain {topic} simply.")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"topic": "LoRA"}))
