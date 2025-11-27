import json
import os
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
from db import SessionLocal, Product, Base, engine

# ===========================================================
# CONFIGURE GEMINI API
# ===========================================================
load_dotenv()  # Load from .env file

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY environment variable not set")
genai.configure(api_key=GEMINI_API_KEY)

# ===========================================================
# GEMINI EMBEDDING MODEL (Free Tier)
# ===========================================================
print("📦 Using Gemini embedding model (text-embedding-004)...")
EMBEDDING_MODEL = "models/text-embedding-004"


def get_gemini_embedding(text: str) -> list:
    """Get embedding from Gemini's free tier embedding model."""
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_document"  # Use document task for ingestion
        )
        return result['embedding']
    except Exception as e:
        print(f"⚠️ Gemini embedding error: {e}")
        raise


print("✅ Gemini embedding model ready!")

# ===========================================================
# CREATE / CONNECT CHROMA DB
# ===========================================================
chroma_client = chromadb.PersistentClient(path="./laptop_db")

collection = chroma_client.get_or_create_collection(
    name="laptops",
    metadata={"hnsw:space": "cosine"}
)


# ===========================================================
# HELPER FUNCTIONS
# ===========================================================
def sanitize(value):
    """Sanitize value for ChromaDB (no None allowed)."""
    if value is None:
        return "unknown"
    return str(value)


def build_embedding_text(item: dict) -> str:
    """Build text for embedding from laptop data."""
    return (
        f"Name: {item.get('name', 'unknown')}. "
        f"CPU: {item.get('cpu', 'unknown')}. "
        f"RAM: {item.get('ram', 'unknown')} GB. "
        f"Storage: {item.get('storage', 'unknown')} GB. "
        f"GPU: {item.get('gpu', 'unknown')}. "
        f"Price: {item.get('price', 'unknown')}. "
        f"Description: {item.get('description', '')}"
    )


def parse_price(price_val) -> float:
    """Parse price from various formats."""
    if price_val is None:
        return 0.0
    if isinstance(price_val, (int, float)):
        return float(price_val)
    # Remove currency symbols and commas
    price_str = str(price_val).replace("₹", "").replace(",", "").replace(" ", "").strip()
    try:
        return float(price_str)
    except ValueError:
        return 0.0


# ===========================================================
# INGEST DATA INTO SQL + VECTOR DATABASE
# ===========================================================
def ingest():
    """Ingest laptop data into both SQL and ChromaDB."""
    import os
    
    # Try multiple possible paths for the JSON file
    possible_paths = [
        "final_laptops.json",
        "../final_laptops.json",
        os.path.join(os.path.dirname(__file__), "..", "final_laptops.json"),
        os.path.join(os.path.dirname(__file__), "final_laptops.json"),
    ]
    
    data = None
    json_path = None
    
    for path in possible_paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                json_path = path
                print(f"📥 Loaded data from: {os.path.abspath(path)}")
                break
        except FileNotFoundError:
            continue
    
    if data is None:
        print("❌ final_laptops.json not found in any of the expected locations!")
        print("   Searched in:", possible_paths)
        return
    
    print(f"🔍 Found {len(data)} laptops")
    
    # Show sample image URL for verification
    if data and data[0].get("image_url"):
        print(f"📷 Sample image URL: {data[0].get('image_url')[:50]}...")
    
    # Prepare for ChromaDB
    ids = []
    embeddings = []
    metadatas = []
    documents = []
    
    # SQL Session
    session = SessionLocal()
    
    try:
        # Clear existing data
        session.query(Product).delete()
        session.commit()
        
        for idx, item in enumerate(data):
            product_id = f"prod_{idx + 1}"
            
            # Parse price
            price = parse_price(item.get("price"))
            
            # Get and validate image URL
            image_url = item.get("image_url", "")
            if image_url and not image_url.startswith("http"):
                image_url = ""  # Clear invalid URLs
            
            # Get and validate product URL
            product_url = item.get("product_url", "")
            if product_url and not product_url.startswith("http"):
                product_url = ""
            
            # Add to SQL database with verified URLs
            product = Product(
                product_id=product_id,
                name=sanitize(item.get("name")),
                price=price,
                cpu=sanitize(item.get("cpu")),
                ram=sanitize(item.get("ram")),
                storage=sanitize(item.get("storage")),
                gpu=sanitize(item.get("gpu")),
                description=sanitize(item.get("description")),
                raw_description=sanitize(item.get("raw_description", "")),
                image_url=image_url if image_url else "",
                product_url=product_url if product_url else "",
                in_stock=True
            )
            session.add(product)
            
            # Prepare for ChromaDB (only store product_id, we'll fetch details from SQL)
            text = build_embedding_text(item)
            emb = get_gemini_embedding(text)  # Use Gemini embedding
            
            ids.append(product_id)
            embeddings.append(emb)
            documents.append(text)
            metadatas.append({
                "product_id": product_id,
                "name": sanitize(item.get("name")),
                "cpu": sanitize(item.get("cpu")),
                "ram": sanitize(item.get("ram")),
                "storage": sanitize(item.get("storage")),
                "gpu": sanitize(item.get("gpu")),
                "price": price,
            })
            
            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(data)} laptops...")
        
        session.commit()
        print(f"✅ Added {len(data)} products to SQL database!")
        
    except Exception as e:
        session.rollback()
        print(f"❌ SQL Error: {e}")
        raise
    finally:
        session.close()
    
    # Add to ChromaDB
    try:
        # Delete existing collection and recreate
        try:
            chroma_client.delete_collection("laptops")
        except Exception:
            pass
        
        collection = chroma_client.get_or_create_collection(
            name="laptops",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Add in batches
        batch_size = 50
        for i in range(0, len(ids), batch_size):
            end_idx = min(i + batch_size, len(ids))
            collection.add(
                ids=ids[i:end_idx],
                embeddings=embeddings[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx]
            )
        
        print(f"✅ Added {len(ids)} embeddings to ChromaDB!")
        
    except Exception as e:
        print(f"❌ ChromaDB Error: {e}")
        raise
    
    print("\n🎉 Data ingestion complete!")


if __name__ == "__main__":
    ingest()