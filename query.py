import chromadb
from sentence_transformers import SentenceTransformer


# ===========================================================
# LOAD THE EMBEDDING MODEL
# ===========================================================
model = SentenceTransformer("all-MiniLM-L6-v2")


# ===========================================================
# CONNECT TO CHROMA (NEW API - 2025)
# ===========================================================
db = chromadb.PersistentClient(path="./laptop_db")
collection = db.get_collection("laptops")



# ===========================================================
# SANITIZE metadata before printing
# ===========================================================
def safe(x):
    return "unknown" if x in [None, "None", "null", ""] else x



# ===========================================================
# MAIN SEARCH FUNCTION
# ===========================================================
def search_laptops(query, top_k=5):
    print(f"\n🔍 Query: {query}")

    embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k
    )

    if len(results["metadatas"]) == 0:
        print("\n❌ No results found.")
        return

    metadatas = results["metadatas"][0]
    docs = results["documents"][0]

    for i, meta in enumerate(metadatas):
        print("\n" + "=" * 80)
        print(f"🏆 Rank #{i+1}")
        print(f"Product id",safe(meta.get("product_id")))
        print("📌 Name:", safe(meta.get("name")))
        print("⚙️  CPU:", safe(meta.get("cpu")))
        print("💾 RAM:", safe(meta.get("ram")), "GB")
        print("📦 Storage:", safe(meta.get("storage")), "GB")
        print("🎮 GPU:", safe(meta.get("gpu")))
        print("💸 Price:", safe(meta.get("price")))
        print("🔗 URL:", safe(meta.get("url")))
        print("🖼️ Image:", safe(meta.get("image")))



# ===========================================================
# DEMO RUN
# ===========================================================
if __name__ == "__main__":
    search_laptops("best laptop under 30000", top_k=5)
