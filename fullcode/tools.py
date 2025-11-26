import json
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any

import chromadb
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field

from db import SessionLocal, Product, Order, Cart


# ===========================================================
# PYDANTIC SCHEMAS FOR PRODUCT DATA
# ===========================================================
class ProductSchema(BaseModel):
    """Schema for product data with validated image URL."""
    product_id: str
    name: str
    price: float
    cpu: str = "N/A"
    ram: str = "N/A"
    storage: str = "N/A"
    gpu: str = "N/A"
    description: str = ""
    image_url: str = ""
    product_url: str = ""
    in_stock: bool = True
    similarity: float = 0.0

    @property
    def has_valid_image(self) -> bool:
        """Check if image URL is valid and accessible."""
        return bool(
            self.image_url and 
            self.image_url != 'unknown' and 
            self.image_url.startswith('http')
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "product_id": self.product_id,
            "name": self.name,
            "price": self.price,
            "cpu": self.cpu,
            "ram": self.ram,
            "storage": self.storage,
            "gpu": self.gpu,
            "description": self.description,
            "image_url": self.image_url,
            "product_url": self.product_url,
            "in_stock": self.in_stock,
            "similarity": self.similarity
        }


class ProductSearchResult(BaseModel):
    """Schema for search results with products array for frontend."""
    products: List[ProductSchema] = Field(default_factory=list)
    product_ids: List[str] = Field(default_factory=list)
    query: str = ""
    total_found: int = 0
    
    def to_json_array(self) -> str:
        """Return products as JSON array string for frontend."""
        return json.dumps([p.to_dict() for p in self.products], indent=2)
    
    def get_product_ids_array(self) -> List[str]:
        """Return list of product IDs."""
        return self.product_ids


class SearchResponse(BaseModel):
    """Complete search response with display text and structured data."""
    display_text: str = ""
    products_array: List[Dict[str, Any]] = Field(default_factory=list)
    product_ids: List[str] = Field(default_factory=list)
    total_found: int = 0
    query: str = ""


# ===========================================================
# HELPER: FETCH PRODUCT FROM SQL DATABASE
# ===========================================================
def get_product_from_db(product_id: str) -> Optional[ProductSchema]:
    """Fetch product with verified image URL from SQL database."""
    session = SessionLocal()
    try:
        product = session.query(Product).filter(
            Product.product_id == product_id
        ).first()
        
        if product:
            return ProductSchema(
                product_id=product.product_id,
                name=product.name or "Unknown",
                price=product.price or 0.0,
                cpu=product.cpu or "N/A",
                ram=product.ram or "N/A",
                storage=product.storage or "N/A",
                gpu=product.gpu or "N/A",
                description=product.description or "",
                image_url=product.image_url or "",
                product_url=product.product_url or "",
                in_stock=product.in_stock if product.in_stock is not None else True
            )
        return None
    finally:
        session.close()


def get_products_from_db(product_ids: List[str]) -> Dict[str, ProductSchema]:
    """Fetch multiple products with verified image URLs from SQL database."""
    session = SessionLocal()
    try:
        products = session.query(Product).filter(
            Product.product_id.in_(product_ids)
        ).all()
        
        result = {}
        for product in products:
            result[product.product_id] = ProductSchema(
                product_id=product.product_id,
                name=product.name or "Unknown",
                price=product.price or 0.0,
                cpu=product.cpu or "N/A",
                ram=product.ram or "N/A",
                storage=product.storage or "N/A",
                gpu=product.gpu or "N/A",
                description=product.description or "",
                image_url=product.image_url or "",
                product_url=product.product_url or "",
                in_stock=product.in_stock if product.in_stock is not None else True
            )
        return result
    finally:
        session.close()


def format_product_card(product: ProductSchema, index: int) -> str:
    """Format a product as a nice display card with image."""
    output = f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    output += f"**{index}. {product.name}**\n"
    
    # Add image if available (from verified SQL database)
    if product.has_valid_image:
        output += f"\n🖼️ **Image:** {product.image_url}\n"
    
    output += (
        f"\n"
        f"   💰 **Price:** ₹{product.price:,.0f}\n"
        f"   🔲 **CPU:** {product.cpu}\n"
        f"   🧠 **RAM:** {product.ram}\n"
        f"   💾 **Storage:** {product.storage}\n"
        f"   🎮 **GPU:** {product.gpu}\n"
    )
    
    if product.similarity > 0:
        output += f"   📊 **Match Score:** {product.similarity:.0%}\n"
    
    output += f"   🆔 **Product ID:** `{product.product_id}`\n"
    
    if product.in_stock:
        output += f"   ✅ **In Stock**\n"
    else:
        output += f"   ❌ **Out of Stock**\n"
    
    output += "\n"
    return output


# ===========================================================
# INITIALIZE MODELS & CLIENTS
# ===========================================================
print("🔧 Loading tools...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./laptop_db")

try:
    collection = chroma_client.get_collection(name="laptops")
    print(f"✅ Connected to ChromaDB ({collection.count()} laptops)")
except Exception:
    collection = chroma_client.get_or_create_collection(
        name="laptops",
        metadata={"hnsw:space": "cosine"}
    )
    print("⚠️ ChromaDB collection empty - run embeddings.py first")


# ===========================================================
# HELPER FUNCTIONS
# ===========================================================
def get_user_id(config: RunnableConfig) -> str:
    """Extract user_id from config or return default."""
    if config and "configurable" in config:
        return config["configurable"].get("user_id", "guest")
    return "guest"


# ===========================================================
# TOOL: SEMANTIC SEARCH
# ===========================================================
@tool
def semantic_search_laptops(
    query: str,
    max_price: Optional[float] = None,
    min_ram: Optional[int] = None,
    top_k: int = 3
) -> str:
    """
    Search laptops using natural language query. Always returns 2-3 products with verified images from database.
    
    Args:
        query: Natural language search (e.g., "gaming laptop with RTX GPU under 80000")
        max_price: Maximum price filter in rupees (optional)
        min_ram: Minimum RAM in GB (optional)
        top_k: Number of results (default 3, minimum 2)
    
    Returns:
        Formatted list of matching laptops with details, verified images, and follow-up questions
    """
    try:
        # Ensure we always show at least 2-3 products
        top_k = max(top_k, 3)
        
        # Generate query embedding
        query_embedding = embedding_model.encode(query).tolist()
        
        # Query ChromaDB for semantic matching
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 3, 30),  # Get extra for filtering
            include=["metadatas", "documents", "distances"]
        )
        
        if not results["ids"][0]:
            return "❌ No laptops found matching your query. Try different keywords.\n\n❓ **Can you tell me more about what you're looking for?**\n- What's your budget range?\n- What will you primarily use the laptop for?"
        
        # Collect product IDs and their similarities
        product_candidates = []
        for id_, meta, dist in zip(
            results["ids"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            product_id = meta.get('product_id', id_)
            similarity = max(0, 1 - dist)
            product_candidates.append((product_id, similarity))
        
        # Fetch verified product data from SQL database (with correct image URLs)
        product_ids = [p[0] for p in product_candidates]
        db_products = get_products_from_db(product_ids)
        
        # Add similarity scores to products
        for product_id, similarity in product_candidates:
            if product_id in db_products:
                db_products[product_id].similarity = similarity
        
        # Filter and format results
        output = f"🔍 **Here are some laptops matching:** \"{query}\"\n\n"
        count = 0
        products_shown = []
        
        for product_id, similarity in product_candidates:
            if count >= top_k:
                break
            
            if product_id not in db_products:
                continue
                
            product = db_products[product_id]
            
            # Apply price filter
            if max_price and product.price > max_price:
                continue
            
            # Apply RAM filter
            if min_ram:
                try:
                    ram_str = str(product.ram).replace("GB", "").strip()
                    ram_val = int("".join(filter(str.isdigit, ram_str)) or "0")
                    if ram_val < min_ram:
                        continue
                except ValueError:
                    pass
            
            count += 1
            products_shown.append(product_id)
            
            # Use the format_product_card helper with verified image URL
            output += format_product_card(product, count)
        
        if count == 0:
            return "❌ No laptops found matching your filters.\n\n❓ **Let me help you better! Please tell me:**\n- What's your maximum budget?\n- What will you use the laptop for (gaming, work, study)?\n- Any specific brand preference?"
        
        output += f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        
        # Build products array for frontend
        products_array = []
        for pid in products_shown:
            if pid in db_products:
                products_array.append(db_products[pid].to_dict())
        
        # Add products array as JSON at the end (for frontend parsing)
        output += f"📦 **Products Found:** {len(products_shown)}\n"
        output += f"🆔 **Product IDs:** {products_shown}\n\n"
        
        # Add follow-up questions
        output += "❓ **Would you like me to help you further?**\n"
        output += "   • Want to **compare** any of these laptops?\n"
        output += "   • Need **more details** on a specific model?\n"
        output += "   • Looking for something with **different specs**?\n"
        output += f"   • Ready to **add one to your cart**? Just say 'order {products_shown[0]}' or 'add {products_shown[0]} to cart'\n\n"
        
        output += f"💡 *Quick actions: Say 'order {products_shown[0]}' to add to cart, or '{products_shown[0]}' to see details*\n\n"
        
        # Append JSON array for frontend (can be parsed)
        output += "---\n"
        output += f"**[PRODUCTS_DATA]**\n```json\n{json.dumps(products_array, indent=2)}\n```"
        
        return output
        
    except Exception as e:
        return f"❌ Search error: {str(e)}\n\n❓ Please try rephrasing your query or tell me what kind of laptop you need."


# ===========================================================
# TOOL: GET LAPTOP DETAILS
# ===========================================================
@tool
def get_laptop_details(product_id: str) -> str:
    """
    Get detailed information about a specific laptop with image.
    
    Args:
        product_id: The product ID (e.g., "prod_1", "prod_12")
    
    Returns:
        Complete laptop specifications, image, and details with follow-up options
    """
    session = SessionLocal()
    try:
        product = session.query(Product).filter(
            Product.product_id == product_id
        ).first()
        
        if not product:
            # Show some alternatives
            return (
                f"❌ Product with ID '{product_id}' not found.\n\n"
                f"💡 **What would you like to do?**\n"
                f"   • Search for laptops by typing what you need\n"
                f"   • Get recommendations by telling me your use case\n"
                f"   • Browse gaming, office, or student laptops"
            )
        
        # Build detailed response with image
        output = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        output += f"📱 **{product.name}**\n"
        output += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        
        # Add image if available
        if product.image_url and product.image_url != 'unknown' and str(product.image_url).startswith('http'):
            output += f"🖼️ **Product Image:**\n{product.image_url}\n\n"
        
        output += (
            f"🆔 **Product ID:** `{product.product_id}`\n"
            f"💰 **Price:** ₹{product.price:,.0f}\n"
            f"📦 **Availability:** {'✅ In Stock - Ready to Ship!' if product.in_stock else '❌ Out of Stock'}\n\n"
            f"━━━━━━ **SPECIFICATIONS** ━━━━━━\n\n"
            f"🔲 **Processor:** {product.cpu}\n"
            f"🧠 **RAM:** {product.ram}\n"
            f"💾 **Storage:** {product.storage}\n"
            f"🎮 **Graphics:** {product.gpu}\n\n"
        )
        
        if product.description and product.description != 'unknown':
            output += f"📝 **Description:**\n{product.description}\n\n"
        
        if product.product_url and product.product_url != 'unknown':
            output += f"🔗 **Product URL:** {product.product_url}\n\n"
        
        output += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        
        # Add actionable follow-ups with clear product ID
        output += "❓ **What would you like to do next?**\n"
        output += f"   • Say **'order {product.product_id}'** or **'add {product.product_id} to cart'** to purchase\n"
        output += f"   • Say **'compare {product.product_id} with prod_X'** to compare\n"
        output += f"   • Say **'show similar to {product.product_id}'** to see alternatives\n"
        output += "   • Ask me anything about this laptop!\n\n"
        
        # Add product data for frontend (as array for consistency)
        schema = ProductSchema(
            product_id=product.product_id,
            name=product.name,
            brand=product.brand,
            price=product.price,
            image_url=product.image_url,
            product_url=product.product_url,
            cpu=product.cpu,
            ram=product.ram,
            storage=product.storage,
            gpu=product.gpu,
            display=product.display,
            in_stock=product.in_stock
        )
        products_array = [schema.to_dict()]
        output += "---\n"
        output += f"**[PRODUCTS_DATA]**\n```json\n{json.dumps(products_array, indent=2)}\n```"
        
        return output
        
    except Exception as e:
        return f"❌ Error fetching details: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: COMPARE LAPTOPS
# ===========================================================
@tool
def compare_laptops(product_ids: List[str]) -> str:
    """
    Compare multiple laptops side by side.
    
    Args:
        product_ids: List of product IDs to compare (e.g., ["prod_1", "prod_2", "prod_3"])
    
    Returns:
        Side-by-side comparison table with product IDs for ordering
    """
    if len(product_ids) < 2:
        return "❌ Please provide at least 2 product IDs to compare."
    
    if len(product_ids) > 4:
        return "❌ Please compare maximum 4 laptops at a time for readability."
    
    session = SessionLocal()
    try:
        products = session.query(Product).filter(
            Product.product_id.in_(product_ids)
        ).all()
        
        if not products:
            return "❌ No products found with the given IDs."
        
        if len(products) < 2:
            return f"❌ Only found {len(products)} product(s). Need at least 2 to compare."
        
        # Build comparison
        output = "📊 **Laptop Comparison**\n\n"
        
        # Header with Product IDs
        output += "| Spec | " + " | ".join(f"**{p.product_id}**" for p in products) + " |\n"
        output += "|------|" + "|".join(["------"] * len(products)) + "|\n"
        
        # Name row
        output += "| 📛 Name | " + " | ".join(p.name[:25] + "..." if len(p.name) > 25 else p.name for p in products) + " |\n"
        
        # Price row
        output += "| 💰 Price | " + " | ".join(f"₹{p.price:,.0f}" for p in products) + " |\n"
        
        # CPU row
        output += "| 🔲 CPU | " + " | ".join((p.cpu[:20] + "..." if len(str(p.cpu)) > 20 else str(p.cpu)) for p in products) + " |\n"
        
        # RAM row
        output += "| 🧠 RAM | " + " | ".join(str(p.ram) for p in products) + " |\n"
        
        # Storage row
        output += "| 💾 Storage | " + " | ".join(str(p.storage) for p in products) + " |\n"
        
        # GPU row
        output += "| 🎮 GPU | " + " | ".join((p.gpu[:20] + "..." if len(str(p.gpu)) > 20 else str(p.gpu)) for p in products) + " |\n"
        
        # Stock row
        output += "| 📦 Stock | " + " | ".join("✅ Yes" if p.in_stock else "❌ No" for p in products) + " |\n"
        
        # Find best value
        min_price = min(p.price for p in products)
        best_value = [p for p in products if p.price == min_price][0]
        
        output += f"\n💡 **Best Value:** {best_value.name} ({best_value.product_id}) at ₹{best_value.price:,.0f}"
        
        # Product IDs for quick ordering
        output += "\n\n🛒 **Quick Order:** Say `order <product_id>` to add to cart"
        output += "\n📋 **Product IDs:** " + ", ".join(f"`{p.product_id}`" for p in products)
        
        # Build products array for frontend
        products_array = []
        for p in products:
            schema = ProductSchema(
                product_id=p.product_id,
                name=p.name,
                brand=p.brand,
                price=p.price,
                image_url=p.image_url,
                product_url=p.product_url,
                cpu=p.cpu,
                ram=p.ram,
                storage=p.storage,
                gpu=p.gpu,
                display=p.display,
                in_stock=p.in_stock
            )
            products_array.append(schema.to_dict())
        
        # Append JSON for frontend
        output += "\n\n---\n"
        output += f"**[PRODUCTS_DATA]**\n```json\n{json.dumps(products_array, indent=2)}\n```"
        
        return output
        
    except Exception as e:
        return f"❌ Comparison error: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: GET RECOMMENDATIONS
# ===========================================================
@tool
def get_recommendations(
    use_case: str,
    budget: Optional[float] = None
) -> str:
    """
    Get laptop recommendations based on use case and budget. Always shows 2-3 products with images.
    
    Args:
        use_case: What you'll use the laptop for (gaming, coding, office, video editing, student, general)
        budget: Maximum budget in rupees (optional)
    
    Returns:
        Recommended laptops for the use case with images and follow-up questions
    """
    # Map use cases to search queries
    use_case_queries = {
        "gaming": "high performance gaming laptop powerful RTX GPU fast processor high refresh rate",
        "coding": "programming developer laptop fast SSD 16GB RAM good keyboard Linux compatible",
        "office": "business laptop lightweight portable long battery life Microsoft Office",
        "video editing": "content creation laptop powerful GPU 32GB RAM 4K display large SSD",
        "student": "affordable student laptop lightweight long battery good value budget friendly",
        "general": "versatile all-purpose laptop good performance balanced specs value for money",
        "machine learning": "AI machine learning laptop powerful GPU CUDA cores high RAM",
        "graphic design": "creative professional laptop color accurate display powerful GPU",
        "work": "business laptop professional reliable good performance",
        "home": "home use laptop entertainment browsing comfortable",
    }
    
    # Find matching use case
    query = None
    for key, value in use_case_queries.items():
        if key in use_case.lower():
            query = value
            break
    
    if not query:
        query = f"laptop for {use_case} good performance reliable"
    
    # Call semantic search (will show 2-3 products with images)
    result = semantic_search_laptops.invoke({
        "query": query,
        "max_price": budget,
        "top_k": 3  # Always show at least 3 recommendations
    })
    
    header = f"🎯 **Top Recommendations for: {use_case.title()}**\n"
    if budget:
        header += f"💰 Budget: Up to ₹{budget:,.0f}\n"
    header += "\n"
    
    # Add personalized follow-up based on use case
    footer = "\n\n❓ **A few questions to help me refine recommendations:**\n"
    
    if "gaming" in use_case.lower():
        footer += "   • Do you prefer high FPS or better graphics quality?\n"
        footer += "   • Any preference for screen size (15.6\" or 17.3\")?\n"
    elif "coding" in use_case.lower() or "programming" in use_case.lower():
        footer += "   • Do you need Linux compatibility?\n"
        footer += "   • Will you be running VMs or Docker containers?\n"
    elif "student" in use_case.lower():
        footer += "   • Do you need it for specific courses (engineering, design)?\n"
        footer += "   • How important is portability for you?\n"
    else:
        footer += "   • Is portability important to you?\n"
        footer += "   • Do you have any brand preferences?\n"
    
    return header + result + footer


# ===========================================================
# TOOL: FIND SIMILAR PRODUCTS
# ===========================================================
@tool
def find_similar_laptops(product_id: str) -> str:
    """
    Find laptops similar to a given product. Shows 2-3 alternatives with images.
    
    Args:
        product_id: The product ID to find similar laptops for (e.g., "prod_1")
    
    Returns:
        List of similar laptops with images and details
    """
    session = SessionLocal()
    try:
        # Get the reference product
        product = session.query(Product).filter(
            Product.product_id == product_id
        ).first()
        
        if not product:
            return f"❌ Product '{product_id}' not found. Please search for laptops first."
        
        # Build a query based on the product's specs
        search_query = f"{product.name} {product.cpu} {product.ram} {product.gpu}"
        
        # Search for similar products
        result = semantic_search_laptops.invoke({
            "query": search_query,
            "max_price": product.price * 1.3,  # 30% more budget
            "top_k": 4  # Get 4 to exclude the original
        })
        
        header = f"🔄 **Laptops Similar to {product.name}**\n"
        header += f"(Price range: ₹{product.price * 0.7:,.0f} - ₹{product.price * 1.3:,.0f})\n\n"
        
        return header + result
        
    except Exception as e:
        return f"❌ Error finding similar laptops: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: ADD TO CART
# ===========================================================
@tool
def add_to_cart(
    product_id: str,
    quantity: int = 1,
    *,
    config: RunnableConfig
) -> str:
    """
    Add a laptop to the shopping cart.
    
    Args:
        product_id: The product ID to add (e.g., "prod_1")
        quantity: Number of items to add (default 1)
    
    Returns:
        Confirmation message
    """
    user_id = get_user_id(config)
    session = SessionLocal()
    
    try:
        # Verify product exists
        product = session.query(Product).filter(
            Product.product_id == product_id
        ).first()
        
        if not product:
            return f"❌ Product '{product_id}' not found. Use search to find valid products."
        
        if not product.in_stock:
            return f"❌ Sorry, '{product.name}' is currently out of stock."
        
        # Check if already in cart
        cart_item = session.query(Cart).filter(
            Cart.user_id == user_id,
            Cart.product_id == product_id
        ).first()
        
        if cart_item:
            cart_item.quantity += quantity
            msg = f"✅ Updated quantity! Now you have {cart_item.quantity}x **{product.name}** in your cart."
        else:
            cart_item = Cart(
                user_id=user_id,
                product_id=product_id,
                quantity=quantity
            )
            session.add(cart_item)
            msg = f"✅ Added {quantity}x **{product.name}** to your cart!\n💰 Price: ₹{product.price:,.0f}"
        
        session.commit()
        return msg
        
    except Exception as e:
        session.rollback()
        return f"❌ Error adding to cart: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: VIEW CART
# ===========================================================
@tool
def view_cart(*, config: RunnableConfig) -> str:
    """
    View all items in the shopping cart.
    
    Returns:
        Cart contents with itemized prices and total
    """
    user_id = get_user_id(config)
    session = SessionLocal()
    
    try:
        cart_items = session.query(Cart).filter(Cart.user_id == user_id).all()
        
        if not cart_items:
            return "🛒 Your cart is empty.\n\n💡 Use `semantic_search_laptops` to find laptops and `add_to_cart` to add them!"
        
        output = "🛒 **Your Shopping Cart**\n\n"
        total = 0
        
        for i, item in enumerate(cart_items, 1):
            product = session.query(Product).filter(
                Product.product_id == item.product_id
            ).first()
            
            if product:
                subtotal = product.price * item.quantity
                total += subtotal
                output += (
                    f"**{i}. {product.name}**\n"
                    f"   🆔 ID: `{product.product_id}`\n"
                    f"   📦 Qty: {item.quantity}\n"
                    f"   💰 ₹{product.price:,.0f} × {item.quantity} = ₹{subtotal:,.0f}\n\n"
                )
        
        output += f"---\n"
        output += f"**🧾 Subtotal:** ₹{total:,.0f}\n"
        output += f"**🚚 Shipping:** FREE\n"
        output += f"**💰 Total:** ₹{total:,.0f}\n\n"
        output += f"💡 *Use `place_order` to complete your purchase or `remove_from_cart` to modify*"
        
        return output
        
    except Exception as e:
        return f"❌ Error viewing cart: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: REMOVE FROM CART
# ===========================================================
@tool
def remove_from_cart(
    product_id: str,
    *, 
    config: RunnableConfig
) -> str:
    """
    Remove an item from the shopping cart.
    
    Args:
        product_id: The product ID to remove (e.g., "prod_1")
    
    Returns:
        Confirmation message
    """
    user_id = get_user_id(config)
    session = SessionLocal()
    
    try:
        cart_item = session.query(Cart).filter(
            Cart.user_id == user_id,
            Cart.product_id == product_id
        ).first()
        
        if not cart_item:
            return f"❌ Product '{product_id}' is not in your cart."
        
        product = session.query(Product).filter(
            Product.product_id == product_id
        ).first()
        
        product_name = product.name if product else product_id
        
        session.delete(cart_item)
        session.commit()
        
        return f"✅ Removed **{product_name}** from your cart."
        
    except Exception as e:
        session.rollback()
        return f"❌ Error removing from cart: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: CLEAR CART
# ===========================================================
@tool
def clear_cart(*, config: RunnableConfig) -> str:
    """
    Clear all items from the shopping cart.
    
    Returns:
        Confirmation message
    """
    user_id = get_user_id(config)
    session = SessionLocal()
    
    try:
        deleted = session.query(Cart).filter(Cart.user_id == user_id).delete()
        session.commit()
        
        if deleted > 0:
            return f"✅ Cleared {deleted} item(s) from your cart. Cart is now empty."
        else:
            return "🛒 Your cart was already empty."
        
    except Exception as e:
        session.rollback()
        return f"❌ Error clearing cart: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: PLACE ORDER
# ===========================================================
@tool
def place_order(*, config: RunnableConfig) -> str:
    """
    Place an order for all items currently in the cart.
    
    Returns:
        Order confirmation with order ID and details
    """
    user_id = get_user_id(config)
    session = SessionLocal()
    
    try:
        cart_items = session.query(Cart).filter(Cart.user_id == user_id).all()
        
        if not cart_items:
            return "❌ Your cart is empty. Add items before placing an order."
        
        # Generate order ID
        order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
        total = 0
        order_details = []
        
        for item in cart_items:
            product = session.query(Product).filter(
                Product.product_id == item.product_id
            ).first()
            
            if product:
                subtotal = product.price * item.quantity
                total += subtotal
                
                # Create order record
                order = Order(
                    order_id=order_id,
                    user_id=user_id,
                    product_id=item.product_id,
                    quantity=item.quantity,
                    total_price=subtotal,
                    status="confirmed",
                    created_at=datetime.now().isoformat()
                )
                session.add(order)
                order_details.append(f"  • {item.quantity}x {product.name} - ₹{subtotal:,.0f}")
        
        # Clear cart after order
        session.query(Cart).filter(Cart.user_id == user_id).delete()
        session.commit()
        
        return (
            f"🎉 **Order Placed Successfully!**\n\n"
            f"📦 **Order ID:** `{order_id}`\n"
            f"📅 **Date:** {datetime.now().strftime('%B %d, %Y at %I:%M %p')}\n"
            f"📋 **Status:** Confirmed ✅\n\n"
            f"**Items Ordered:**\n" + "\n".join(order_details) + "\n\n"
            f"---\n"
            f"**💰 Order Total:** ₹{total:,.0f}\n"
            f"**🚚 Shipping:** FREE\n\n"
            f"Thank you for your order! 🙏\n"
            f"💡 *Save your Order ID to track your order*"
        )
        
    except Exception as e:
        session.rollback()
        return f"❌ Error placing order: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: CHECK ORDER STATUS
# ===========================================================
@tool
def check_order_status(
    order_id: str,
    *, 
    config: RunnableConfig
) -> str:
    """
    Check the status of an existing order.
    
    Args:
        order_id: The order ID to check (e.g., "ORD-A1B2C3D4")
    
    Returns:
        Order status and details
    """
    session = SessionLocal()
    
    try:
        orders = session.query(Order).filter(Order.order_id == order_id).all()
        
        if not orders:
            return f"❌ Order '{order_id}' not found. Please check the order ID."
        
        # Get first order for common details
        first_order = orders[0]
        
        status_emoji = {
            "pending": "⏳",
            "confirmed": "✅",
            "processing": "🔄",
            "shipped": "🚚",
            "delivered": "📦",
            "cancelled": "❌"
        }
        
        emoji = status_emoji.get(first_order.status.lower(), "📋")
        
        output = (
            f"📦 **Order Status**\n\n"
            f"🆔 **Order ID:** `{order_id}`\n"
            f"📅 **Order Date:** {first_order.created_at[:10] if first_order.created_at else 'N/A'}\n"
            f"{emoji} **Status:** {first_order.status.upper()}\n\n"
            f"**Items:**\n"
        )
        
        total = 0
        for order in orders:
            product = session.query(Product).filter(
                Product.product_id == order.product_id
            ).first()
            
            if product:
                output += f"  • {order.quantity}x {product.name} - ₹{order.total_price:,.0f}\n"
                total += order.total_price
        
        output += f"\n**💰 Total:** ₹{total:,.0f}"
        
        return output
        
    except Exception as e:
        return f"❌ Error checking order: {str(e)}"
    finally:
        session.close()


# ===========================================================
# TOOL: LIST ALL ORDERS
# ===========================================================
@tool
def list_my_orders(*, config: RunnableConfig) -> str:
    """
    List all orders placed by the current user.
    
    Returns:
        List of all orders with their status
    """
    user_id = get_user_id(config)
    session = SessionLocal()
    
    try:
        # Get unique order IDs for this user
        orders = session.query(Order).filter(Order.user_id == user_id).all()
        
        if not orders:
            return "📋 You haven't placed any orders yet.\n\n💡 Search for laptops and add them to cart to place an order!"
        
        # Group by order_id
        order_groups = {}
        for order in orders:
            if order.order_id not in order_groups:
                order_groups[order.order_id] = {
                    "status": order.status,
                    "date": order.created_at,
                    "total": 0,
                    "items": 0
                }
            order_groups[order.order_id]["total"] += order.total_price
            order_groups[order.order_id]["items"] += order.quantity
        
        output = "📋 **Your Orders**\n\n"
        
        for order_id, info in order_groups.items():
            output += (
                f"🆔 `{order_id}`\n"
                f"   📅 {info['date'][:10] if info['date'] else 'N/A'}\n"
                f"   📦 {info['items']} item(s) | 💰 ₹{info['total']:,.0f}\n"
                f"   Status: {info['status'].upper()}\n\n"
            )
        
        return output
        
    except Exception as e:
        return f"❌ Error listing orders: {str(e)}"
    finally:
        session.close()


# ===========================================================
# EXPORT ALL TOOLS
# ===========================================================
all_tools = [
    semantic_search_laptops,
    get_laptop_details,
    compare_laptops,
    get_recommendations,
    find_similar_laptops,
    add_to_cart,
    view_cart,
    remove_from_cart,
    clear_cart,
    place_order,
    check_order_status,
    list_my_orders,
]

print(f"✅ Loaded {len(all_tools)} tools")