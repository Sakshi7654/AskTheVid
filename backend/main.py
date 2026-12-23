from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.retrievers import BM25Retriever

load_dotenv()
app = FastAPI()  # this creates a web server


# With "*", any website you visit could call your local server and use up your Gemini quota. Your extension doesn't need it, because host_permissions already lets it reach the server.
# Allow your Chrome extension to call this server
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# main model for final cited answers
# llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.2)
primary = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash", thinking_level="low", max_retries=2
)
backup = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)

llm = primary.with_fallbacks([backup])

# smaller, faster model for RAG helper steps
fast_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

db = Chroma(
    collection_name="youtube",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# simple in memory store for BM25 keyword retrievers 
bm25_cache: dict[str, BM25Retriever] = {}
chat_history_store: dict[str, List] = {}

# By default, this BM25 retriever just splits text on spaces, so Attention, attention and attention? count as three different word
def tokenize(text: str):
    return [w.strip(".,?!:;\"'()[]।") for w in text.lower().split()]


# chroma db structure:
# each row is a chunk
# in each row ->   id(each chunk unique id), document(text), embedding, metadata(video_id)


# db.get() reads col by col not row by row, returns a dictionary, not returns embeddings unless asked
# returns:
# existing = {
#     "ids":       ["a1", "b2", "c3"],
#     "documents": ["[0:00] hello...", "[1:10] next...", "[2:30] finally..."],    # not langchain doc objects
#     "metadatas": [{"video_id": "xyz"}, {"video_id": "xyz"}, {"video_id": "xyz"}],   # list of dict
# }


 # bm25_cache = {"xyz": BM25Retriever}       # dict: video_id -> retriever
 # inside this retriever, docs, the full chnunks, k, doc_freqs=[{"abc":2, "hgf":3}, {"yte":3, "iwi":32}]  position defining the chunk number


# load, split, embed, store
def index_video(video_id: str):
    existing = db.get(where={"video_id": video_id})   # stored as metadata
    if existing["ids"]:
        # Rebuild BM25 cache from Chroma if server restarted
        if video_id not in bm25_cache:
            texts = existing["documents"]           # ["[0:00] hello", "[1:10] next"]
            metas = existing["metadatas"]           # [{...}, {...}]
            docs = []
            #  zip gives one pair at a time: ("[0:00] hello", {"video_id": "xyz"})
            for text, meta in zip(texts, metas):
                doc = Document(page_content=text, metadata=meta)
                docs.append(doc)
            bm25 = BM25Retriever.from_documents(docs,preprocess_func=tokenize) # build the chunks
            bm25.k = 5      # top5 
            bm25_cache[video_id] = bm25   # retriever add kar diya in cache
        return

    try:
        transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])  # ye hame timestamp ke base pe milta hai...a list of dictionaries that conatains, text, start time and duration it is shown on the screen 

        # put a timestamp on every line so the model can cite it
        text = "\n".join(
            f"[{int(s.start // 60)}:{int(s.start % 60):02d}] {s.text}" for s in transcript # a line spoken at 125 seconds becomes [2:05]
        )
    except TranscriptsDisabled:
        raise HTTPException(status_code=400, detail="No captions available for this video.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch transcript: {str(e)}")


    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    docs = splitter.split_documents([Document(page_content=text, metadata={"video_id":video_id})])
    db.add_documents(docs)

    # build and cache BM25 retriever for hybrid search
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = 5
    bm25_cache[video_id] = bm25


#  query rewriting ...vague and ambigous to standalone query
def rewrite_query(question: str, history: List) -> str:
    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the conversation history and the user's latest question, "
            "rewrite the question into a clear, standalone, unambiguous search query. "
            "Do NOT answer the question. Return ONLY the rewritten query."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    chain = rewrite_prompt | fast_llm | StrOutputParser()
    return chain.invoke({"chat_history": history, "question": question}).strip()


# one->many queries
def generate_multi_queries(standalone_query: str) -> List[str]:
    multi_prompt = ChatPromptTemplate.from_template(
        """Generate 3 different search query variations of the following question 
to help retrieve the most relevant transcript segments from a YouTube video.
Return ONLY the 3 queries, one per line, with no numbering or bullets.

Original question: {query}"""
    )
    chain = multi_prompt | fast_llm | StrOutputParser()
    raw = chain.invoke({"query": standalone_query})
    queries = [q.strip() for q in raw.split("\n") if q.strip()]
    return [standalone_query] + queries[:3]


# hybrid retrieval-> mmr + keyword + rrf fusion
def get_semantic_retriever(video_id: str):
    return db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 20,
            "lambda_mult": 0.5,
            "filter": {"video_id": video_id},
        },
    )

# RRF merges several ranked lists into one, using only each chunk's position, not its search score. That matters because BM25 and embedding scores are on different scales and can't be added directly.
def reciprocal_rank_fusion(doc_lists, k: int = 60, top_n: int = 6) -> List[Document]:
    """Combines rankings from multiple retrievers & multiple queries into one ranked list."""
    scores: dict[str, float] = {}  # chunk's text -> points
    doc_map: dict[str, Document] = {}  # text -> document

    for docs in doc_lists:
        for rank, doc in enumerate(docs):  # rank=0,1,..
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)  # adding points, if appearing 2 times, more points
    
    # then sort and picks
    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [doc_map[key] for key in sorted_keys[:top_n]]


# hybrid_retrieve collects the search results, and reciprocal_rank_fusion merges them
def hybrid_retrieve(queries: List[str], video_id: str) -> List[Document]:
    semantic_retriever = get_semantic_retriever(video_id)
    bm25_retriever = bm25_cache.get(video_id)

    all_results = []
    for q in queries:
        all_results.append(semantic_retriever.invoke(q))  # this retriever will fetch relevant lis of docs
        if bm25_retriever:
            all_results.append(bm25_retriever.invoke(q))

    return reciprocal_rank_fusion(all_results, top_n=6)


#  keep only relevant lines + timestamps from one doc obj
def compress_documents(docs: List[Document], standalone_query: str) -> str:
    combined_raw = "\n\n---\n\n".join(doc.page_content for doc in docs)

    compression_prompt = ChatPromptTemplate.from_template(
        """Extract ONLY the sentences or lines from the video transcript chunks below 
that are relevant to answering the question. 
CRITICAL: Preserve the exact [MM:SS] timestamps in front of every extracted line. 
Do NOT add any extra commentary or answer the question.

Question: {query}

Transcript chunks:
{chunks}"""
    )
    chain = compression_prompt | fast_llm | StrOutputParser()
    return chain.invoke({"query": standalone_query, "chunks": combined_raw}).strip()



def optimize_context_window(context_text: str, max_chars: int = 12000) -> str:
    """Caps context size to stay well within token limits and keep latency low."""
    if len(context_text) <= max_chars:
        return context_text
    return context_text[:max_chars] + "\n...[truncated for context limit]"



#  main rag chain
def ask_ques(question: str, video_id: str) -> str:
    index_video(video_id)

    # keep only the last 6 messages (3 turns) for context window optim.
    history = chat_history_store.get(video_id, [])[-6:]

    standalone_query = rewrite_query(question, history)

    multi_queries = generate_multi_queries(standalone_query)

    fused_docs = hybrid_retrieve(multi_queries, video_id)

    compressed_context = compress_documents(fused_docs, standalone_query)

    final_context = optimize_context_window(compressed_context, max_chars=12000)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a helpful YouTube video assistant.
Answer the user's question using ONLY the provided video transcript context.
Always cite the exact timestamps like [2:05] next to every fact or claim you mention.
If the answer is not in the context, say "I don't know based on this video's transcript."

Context:
{context}"""
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    final_chain = prompt | llm | StrOutputParser()

    answer = final_chain.invoke({
        "context": final_context,
        "chat_history": history,
        "question": question,
    })

    # update chat history
    if video_id not in chat_history_store:
        chat_history_store[video_id] = []
    chat_history_store[video_id].append(HumanMessage(content=question))
    chat_history_store[video_id].append(AIMessage(content=answer))

    return answer


#  fastapi endpt
class ChatRequest(BaseModel):
    video_id: str
    question: str


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    answer = ask_ques(req.question, req.video_id)
    return {"answer": answer}





# augmentation
# def ask_ques(question:str, video_id:str):

#     prompt=ChatPromptTemplate.from_template(
#         """You are a helpful YouTube video assistant.
#         Answer the question using ONLY the following context from the video transcript.
#         If the answer isn't in the transcript, say you don't know.

#         Context:
#         {context}

#         Question: {question}""",
#         # input_variables=['context','question']  # it auto detects variables, no need to paas
#     )
#     # retrieved_docs=get_retriever(video_id).invoke(question) # isme page_content and metadata both

#     parallel_chain=RunnableParallel({
#         'context':get_retriever(video_id) | RunnableLambda(format_docs),
#         'question':RunnablePassthrough()
#     })
#     parser=StrOutputParser()

#     main_chain=parallel_chain | prompt | llm | parser

#     answer = main_chain.invoke(question)

#     return answer # no .content as we are using parser