# arch_simple_langgraph.py
import os, sys
import chromadb
from sentence_transformers import SentenceTransformer
from langgraph.func import task, entrypoint
from langchain_google_genai import ChatGoogleGenerativeAI

# --- init LLM + embedding + chroma
LLM = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="AIzaSyAN2mHhNdAKYKypKIT3S2wjKFyAXoCOSbg",temperature=0.0, max_output_tokens=512)
embed = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./laptop_db")
collection = chroma_client.get_or_create_collection(name="laptops")

# -------------------------
# Node: classify_intent
# -------------------------
@task()
def classify_intent_node(inputs: dict) -> dict:
    text = inputs.get("text","")
    prompt = (
        "Label this user query as one of: search_products, general_question. "
        "Return exactly one label (no extra text).\n"
        f"User query: '''{text}'''"
    )
    resp = LLM.invoke([{"role":"user","content":prompt}])
    label = getattr(resp, "content", str(resp)).strip().split()[0].lower()
    if label not in {"search_products","general_question"}:
        # default safe fallback
        label = "general_question"
    return {"intent": label}

# -------------------------
# Node: search_vectordb
# -------------------------
@task()
def search_vectordb_node(inputs: dict) -> dict:
    text = inputs.get("text","")
    top_k = int(inputs.get("top_k", 5))
    q_emb = embed.encode(text).tolist()
    res = collection.query(query_embeddings=[q_emb], n_results=top_k, include=["ids","metadatas","documents","distances"])
    ids = res.get("ids", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    docs = res.get("documents", [[]])[0]
    dists = res.get("distances", [[]])[0]
    hits = []
    for i, _id in enumerate(ids):
        hits.append({
            "id": _id,
            "metadata": metas[i] if i < len(metas) else {},
            "document": docs[i] if i < len(docs) else "",
            "distance": dists[i] if i < len(dists) else None
        })
    return {"hits": hits}

# -------------------------
# Node: response
# -------------------------
@task()
def response_node(inputs: dict) -> dict:
    text = inputs.get("text","")
    hits = inputs.get("hits", None)

    if hits:  # user wanted product search — include product context in prompt
        # prepare compact context
        context_parts = []
        for h in hits[:6]:
            md = h.get("metadata", {})
            name = md.get("name","unknown")
            price = md.get("price","unknown")
            doc = h.get("document","")
            context_parts.append(f"Product: {name} | Price: {price}\n{doc}")
        context = "\n\n".join(context_parts)
        prompt = (
            "You are a concise product assistant. Use the context below (product snippets) to answer the user. "
            "First answer the user's question, then list the top products with id and short reason why each matches.\n\n"
            f"Context:\n{context}\n\nUser query: {text}\n\nAnswer:"
        )
        resp = LLM.invoke([{"role":"user","content":prompt}])
        answer = getattr(resp, "content", str(resp)).strip()
        return {"reply": answer, "products": hits}
    else:
        # general question -> LLM alone
        prompt = (
            "You are a concise, factual assistant. Answer the user's question directly.\n\n"
            f"Question: {text}\n\nAnswer:"
        )
        resp = LLM.invoke([{"role":"user","content":prompt}])
        answer = getattr(resp, "content", str(resp)).strip()
        return {"reply": answer}

# -------------------------
# Entrypoint: router
# -------------------------
@entrypoint()
def chat_entrypoint(inputs: dict) -> dict:
    # inputs: { user_id, text }
    text = inputs.get("text","")
    ci = classify_intent_node.invoke({"text": text})
    intent = ci.get("intent","general_question")

    if intent == "search_products":
        search = search_vectordb_node.invoke({"text": text, "top_k": 6})
        hits = search.get("hits", [])
        resp = response_node.invoke({"text": text, "hits": hits})
        return {"reply": resp.get("reply",""), "products": resp.get("products",[]), "intent": intent}
    else:
        # general_question
        resp = response_node.invoke({"text": text})
        return {"reply": resp.get("reply",""), "intent": intent}

# If you want a tiny terminal runner:
if __name__ == "__main__":
    print("Simple LangGraph architecture runner. Type 'exit' to quit.")
    while True:
        try:
            q = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nbye")
            break
        if q.lower() in {"exit","quit"}:
            print("bye")
            break
        out = chat_entrypoint.invoke({"user_id":"term","text":q})
        print("Bot:", out.get("reply",""))
        if out.get("products"):
            print("Products:")
            for p in out["products"]:
                md = p.get("metadata",{})
                print(f"- {md.get('name','unknown')} (id={p.get('id')}) price={md.get('price','unknown')}")
        print("---")
