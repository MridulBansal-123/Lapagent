# import json
# import chromadb
# from sentence_transformers import SentenceTransformer


# # ===========================================================
# # LOAD EMBEDDING MODEL
# # ===========================================================
# model = SentenceTransformer("all-MiniLM-L6-v2")


# # ===========================================================
# # CREATE / CONNECT CHROMA DB (NEW API - 2025)
# # ===========================================================
# chroma_client = chromadb.PersistentClient(path="./laptop_db")

# collection = chroma_client.get_or_create_collection(
#     name="laptops",
#     metadata={"hnsw:space": "cosine"}
# )



# # ===========================================================
# # BUILD EMBEDDING TEXT
# # ===========================================================
# def build_embedding_text(item):
#     return (
#         f"Name: {item.get('name','unknown')}. "
#         f"CPU: {item.get('cpu','unknown')}. "
#         f"RAM: {item.get('ram','unknown')} GB. "
#         f"Storage: {item.get('storage','unknown')} GB. "
#         f"GPU: {item.get('gpu','unknown')}. "
#         f"Price: {item.get('price','unknown')}. "
#         f"Description: {item.get('description','')}"
#     )



# # ===========================================================
# # SANITIZE METADATA (FIX FOR YOUR ERROR)
# # ===========================================================
# def sanitize(value):
#     if value is None:
#         return "unknown"    # Chroma does NOT allow None
#     return value



# # ===========================================================
# # INGEST DATA INTO VECTOR DATABASE
# # ===========================================================
# def ingest():
#     print("📥 Loading final_laptops.json...")
#     data = json.load(open("final_laptops.json", "r", encoding="utf-8"))

#     print(f"🧪 Creating embeddings for {len(data)} laptops...")

#     ids = []
#     embeddings = []
#     metadatas = []
#     documents = []

#     for idx, item in enumerate(data):
#         text = build_embedding_text(item)
#         emb = model.encode(text).tolist()

#         doc_id = f"laptop-{idx}"

#         ids.append(doc_id)
#         embeddings.append(emb)
#         documents.append(text)

#         metadatas.append({
#             "name": sanitize(item.get("name")),
#             "cpu": sanitize(item.get("cpu")),
#             "ram": sanitize(item.get("ram")),
#             "storage": sanitize(item.get("storage")),
#             "gpu": sanitize(item.get("gpu")),
#             "price": sanitize(item.get("price")),
#             "url": sanitize(item.get("product_url")),
#             "image": sanitize(item.get("image_url")),
#         })

#     collection.add(
#         ids=ids,
#         embeddings=embeddings,
#         documents=documents,
#         metadatas=metadatas
#     )

#     print("✅ Embeddings stored successfully in ChromaDB!")



# if __name__ == "__main__":
#     ingest()



#################################33
import json
import chromadb
from sentence_transformers import SentenceTransformer
from db import SessionLocal, Product


# ===========================================================
# LOAD EMBEDDING MODEL
# ===========================================================
model = SentenceTransformer("all-MiniLM-L6-v2")


# ===========================================================
# CONNECT TO CHROMA DB (NEW API)
# ===========================================================
chroma_client = chromadb.PersistentClient(path="./laptop_db")

collection = chroma_client.get_or_create_collection(
    name="laptops",
    metadata={"hnsw:space": "cosine"}
)


# ===========================================================
# EMBEDDING TEXT BUILDER
# ===========================================================
def build_embedding_text(item):
    return (
        f"Name: {item.get('name','unknown')}. "
        f"CPU: {item.get('cpu','unknown')}. "
        f"RAM: {item.get('ram','unknown')} GB. "
        f"Storage: {item.get('storage','unknown')} GB. "
        f"GPU: {item.get('gpu','unknown')}. "
        f"Price: {item.get('price','unknown')}. "
        f"Description: {item.get('description','')}"
    )


# ===========================================================
# SANITIZER → Chroma does NOT allow None
# ===========================================================
def sanitize(value):
    if value is None:
        return "unknown"
    return value


# ===========================================================
# INGEST INTO SQL + CHROMA
# ===========================================================
def ingest():
    print("📥 Loading final_laptops.json...")
    items = json.load(open("final_laptops.json", "r", encoding="utf-8"))

    print(f"🧪 Creating embeddings for {len(items)} laptops...")

    session = SessionLocal()

    ids = []
    embeddings = []
    metadatas = []
    documents = []

    for idx, item in enumerate(items):

        # -----------------------------------------
        # CONSISTENT PRODUCT ID
        # -----------------------------------------
        product_id = f"prod_{idx + 1}"

        # -----------------------------------------
        # INSERT INTO SQL
        # -----------------------------------------
        db_item = Product(
            product_id=product_id,
            name=item.get("name"),
            price=item.get("price"),
            cpu=item.get("cpu"),
            ram=item.get("ram"),
            storage=item.get("storage"),
            gpu=item.get("gpu"),
            description=item.get("description"),
            raw_description=item.get("raw_description", None),
            image_url=item.get("image_url"),
            product_url=item.get("product_url"),
            in_stock=True
        )

        session.add(db_item)

        # -----------------------------------------
        # PREP FOR VECTOR DB
        # -----------------------------------------
        emb_text = build_embedding_text(item)
        emb = model.encode(emb_text).tolist()

        ids.append(product_id)
        embeddings.append(emb)
        documents.append(emb_text)

        # sanitized metadata
        metadatas.append({
            "product_id": product_id,
            "name": sanitize(item.get("name")),
            "cpu": sanitize(item.get("cpu")),
            "ram": sanitize(item.get("ram")),
            "storage": sanitize(item.get("storage")),
            "gpu": sanitize(item.get("gpu")),
            "price": sanitize(item.get("price")),
            "url": sanitize(item.get("product_url")),
            "image": sanitize(item.get("image_url")),
        })

    session.commit()
    session.close()
    print("✔ SQL Insert Completed")

    # -----------------------------------------
    # Add vectors to Chroma
    # -----------------------------------------
    print("📡 Storing embeddings in Chroma...")

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print("🎉 DONE!")
    print("✔ SQL + Chroma updated")
    print("✔ Product IDs consistent across system")


if __name__ == "__main__":
    ingest()
