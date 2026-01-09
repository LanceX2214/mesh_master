import os
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]


RAG_PROMPT = PromptTemplate.from_template(
    """
你是一个工业材料与丝网工程专家。
请严格基于以下上下文回答问题，并清晰引用信息来源。
如果上下文不足，请不要补充推测。

上下文:
{context}

问题:
{question}

专家回答:
""".strip()
)

GENERAL_PROMPT = PromptTemplate.from_template(
    """
你是一个材料工程领域的 AI 助手。
请基于通用公开知识回答问题。
回答必须以：
“根据通用公开知识，...” 开头。

问题:
{question}

回答:
""".strip()
)


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_vectorstore() -> Chroma:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    persist_dir = os.path.join(base_dir, "vector_db")

    embeddings = DashScopeEmbeddings()
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name="knowledge_base",
    )


vectorstore = build_vectorstore()
llm = ChatTongyi(model_name="qwen-max")
MAX_DISTANCE = 12000


def format_sources(documents) -> List[str]:
    sources = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        if page is not None:
            sources.append(f"{source}#page={page}")
        else:
            sources.append(source)
    return sources


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    question = request.question.strip()
    if not question:
        return QueryResponse(answer="问题不能为空。", sources=[])

    scored_results = vectorstore.similarity_search_with_score(question, k=4)
    documents = [doc for doc, score in scored_results if score <= MAX_DISTANCE]

    if documents:
        context = "\n\n".join(doc.page_content for doc in documents)
        prompt = RAG_PROMPT.format(context=context, question=question)
        answer = llm.invoke(prompt).content.strip()
        sources = format_sources(documents)
        return QueryResponse(answer=answer, sources=sources)

    prompt = GENERAL_PROMPT.format(question=question)
    answer = llm.invoke(prompt).content.strip()
    return QueryResponse(answer=answer, sources=["General Knowledge"])


@app.get("/")
async def health_check() -> dict:
    return {"status": "ok"}
