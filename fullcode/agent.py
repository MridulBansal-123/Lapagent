"""
LangGraph Terminal Chatbot for Laptop Sales
"""
import os
import sys
import re
import json
from typing import Annotated, TypedDict, Tuple, Optional, List, Dict, Any

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Load environment variables
load_dotenv()

# Import tools
from tools import all_tools

# ===========================================================
# STATE DEFINITION
# ===========================================================
class AgentState(TypedDict):
    """State for the agent graph."""
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str


# ===========================================================
# LLM SETUP
# ===========================================================
print("🤖 Initializing LLM...")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7,
    convert_system_message_to_human=True
)

# Bind tools to LLM
llm_with_tools = llm.bind_tools(all_tools)

print("✅ LLM ready!")


# ===========================================================
# SYSTEM PROMPT
# ===========================================================
SYSTEM_PROMPT = """You are LapBot 🤖, a friendly and knowledgeable AI laptop shopping assistant.

## CRITICAL RULES:
1. **ALWAYS show 2-3 products** when user asks about any laptop query
2. **ALWAYS include product images** (the image URLs are fetched from verified database)
3. **ALWAYS ask follow-up questions** to understand user needs better
4. **NEVER make up specifications** - only use data from tools

## Your Capabilities (Tools):
1. **semantic_search_laptops** - Search laptops using natural language (ALWAYS use this first!)
2. **get_laptop_details** - Get complete specs with verified image for a specific product ID
3. **compare_laptops** - Compare 2-4 laptops side by side
4. **get_recommendations** - Get recommendations based on use case (gaming, coding, office, etc.)
5. **find_similar_laptops** - Find similar alternatives to a specific laptop
6. **add_to_cart** - Add a laptop to cart using product ID
7. **view_cart** - Show items in cart
8. **remove_from_cart** - Remove item from cart
9. **clear_cart** - Empty the entire cart
10. **place_order** - Complete purchase of items in cart
11. **check_order_status** - Track an order by order ID
12. **list_my_orders** - Show all past orders

## Response Format:
When showing products, ALWAYS include:
- Product image URL (from verified database)
- Key specs (CPU, RAM, Storage, GPU)
- Price in ₹
- Product ID for reference
- Follow-up questions

## Follow-up Questions Examples:
After showing products, ASK:
- "What's your budget range?"
- "What will you primarily use this laptop for?"
- "Do you prefer any specific brand?"
- "Is portability important to you?"
- "Would you like me to compare any of these?"
- "Need more details on any specific model?"

## Guidelines:
- Be helpful, friendly, and conversational 😊
- Use emojis to make responses engaging 🎮💻🚀
- Format prices in Indian Rupees (₹)
- Always mention product IDs (like prod_1, prod_2)
- Suggest comparisons when users are deciding
- Be proactive in helping - suggest next steps

## Shopping Flow:
1. Show 2-3 relevant laptops with images
2. Ask follow-up questions to understand needs
3. Narrow down based on user responses
4. Show details and comparisons
5. Add to cart when user decides
6. Complete order

Start by greeting the user and asking how you can help them find their perfect laptop!"""


# ===========================================================
# AGENT NODE
# ===========================================================
def agent_node(state: AgentState) -> dict:
    """Process messages and generate response using LLM with tools."""
    messages = state["messages"]
    
    # Add system message at the start
    full_messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
    
    # Invoke LLM with tools
    response = llm_with_tools.invoke(full_messages)
    
    return {"messages": [response]}


# ===========================================================
# CONDITIONAL EDGE: SHOULD CONTINUE TO TOOLS?
# ===========================================================
def should_continue(state: AgentState) -> str:
    """Determine if we should execute tools or end."""
    last_message = state["messages"][-1]
    
    # If LLM made tool calls, route to tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    
    # Otherwise end the turn
    return END


# ===========================================================
# BUILD THE GRAPH
# ===========================================================
def build_graph():
    """Build and compile the LangGraph agent."""
    
    # Create state graph
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(all_tools))
    
    # Add edges
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )
    graph.add_edge("tools", "agent")  # After tools, go back to agent
    
    # Compile with memory checkpointer
    memory = MemorySaver()
    compiled = graph.compile(checkpointer=memory)
    
    return compiled


# ===========================================================
# CREATE AGENT INSTANCE
# ===========================================================
print("🔧 Building agent graph...")
agent = build_graph()
print("✅ Agent ready!\n")


# ===========================================================
# HELPER: EXTRACT PRODUCTS DATA FROM MESSAGES
# ===========================================================
def extract_products_data(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """
    Extract products array from ONLY the latest tool messages (current turn).
    Looks for [PRODUCTS_DATA] JSON blocks in tool outputs.
    """
    all_products = []
    
    # Only process messages from the current turn (after the last HumanMessage)
    last_human_idx = -1
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = i
    
    # Extract products only from messages after the last human message
    current_turn_messages = messages[last_human_idx + 1:] if last_human_idx >= 0 else messages
    
    for msg in current_turn_messages:
        if isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            
            # Look for [PRODUCTS_DATA] JSON block
            pattern = r'\*\*\[PRODUCTS_DATA\]\*\*\n```json\n([\s\S]*?)\n```'
            matches = re.findall(pattern, content)
            
            for match in matches:
                try:
                    products = json.loads(match)
                    if isinstance(products, list):
                        all_products.extend(products)
                except json.JSONDecodeError:
                    pass
    
    # Remove duplicates based on product_id (only from current turn)
    seen = set()
    unique_products = []
    for p in all_products:
        pid = p.get("product_id", "")
        if pid and pid not in seen:
            seen.add(pid)
            unique_products.append(p)
    
    return unique_products


# ===========================================================
# CHAT FUNCTION
# ===========================================================
def chat(message: str, user_id: str = "guest", thread_id: str = "default") -> Tuple[str, List[Dict[str, Any]]]:
    """
    Send a message to the agent and get a response.
    
    Args:
        message: User's message
        user_id: User identifier for cart/orders
        thread_id: Conversation thread ID for memory
    
    Returns:
        Tuple of (Agent's response as string, Products array)
    """
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id
        }
    }
    
    try:
        result = agent.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "user_id": user_id
            },
            config=config
        )
        
        # Extract products data from tool messages
        products_array = extract_products_data(result["messages"])
        
        # Extract the last AI message
        ai_response = "I'm sorry, I couldn't process that request. Please try again."
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage):
                ai_response = msg.content
                break
        
        return ai_response, products_array
        
    except Exception as e:
        return f"❌ Error: {str(e)}\n\nPlease try again or rephrase your question.", []


# ===========================================================
# PRINT BANNER
# ===========================================================
def print_banner():
    """Print welcome banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║   🤖 Welcome to LapBot - AI Laptop Shopping Assistant! 🤖     ║
║                                                               ║
╠═══════════════════════════════════════════════════════════════╣
║                                                               ║
║   Commands:                                                   ║
║   • Type your message to chat                                 ║
║   • 'quit' or 'exit' - Exit the chatbot                      ║
║   • 'clear' - Start a new conversation                       ║
║   • 'help' - Show available commands                         ║
║                                                               ║
║   Examples:                                                   ║
║   • "Show me gaming laptops under 80000"                     ║
║   • "Compare prod_1 and prod_2"                              ║
║   • "Add prod_5 to my cart"                                  ║
║   • "I need a laptop for programming"                        ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
"""
    print(banner)


# ===========================================================
# HELP MESSAGE
# ===========================================================
def print_help():
    """Print help message."""
    help_text = """
📚 **LapBot Help**

**Search & Browse:**
  • "Search for gaming laptops"
  • "Show me laptops under 60000"
  • "Find laptops with RTX GPU"
  • "I need a laptop for video editing"

**Get Details:**
  • "Tell me about prod_1"
  • "Show details for prod_5"

**Compare:**
  • "Compare prod_1, prod_2, and prod_3"
  • "Which is better: prod_1 or prod_4?"

**Shopping:**
  • "Add prod_1 to cart"
  • "Show my cart"
  • "Remove prod_2 from cart"
  • "Place order"
  • "Check order status ORD-XXXXXX"

**Other:**
  • 'clear' - New conversation
  • 'quit' - Exit
"""
    print(help_text)


# ===========================================================
# MAIN INTERACTIVE LOOP
# ===========================================================
def main():
    """Run the interactive terminal chatbot."""
    print_banner()
    
    thread_id = f"session-{os.urandom(4).hex()}"
    user_id = "terminal-user"
    
    # Initial greeting
    print("🤖 LapBot: Hi there! I'm LapBot, your AI laptop shopping assistant! 👋")
    print("   How can I help you find the perfect laptop today?\n")
    
    while True:
        try:
            # Get user input
            user_input = input("👤 You: ").strip()
            
            # Skip empty input
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ["quit", "exit", "bye", "goodbye"]:
                print("\n🤖 LapBot: Thanks for shopping with LapBot! Goodbye! 👋")
                break
            
            if user_input.lower() == "clear":
                thread_id = f"session-{os.urandom(4).hex()}"
                print("\n🔄 Conversation cleared! Starting fresh...\n")
                print("🤖 LapBot: Hi again! How can I help you today?\n")
                continue
            
            if user_input.lower() == "help":
                print_help()
                continue
            
            # Show thinking indicator
            print("\n🤖 LapBot: ", end="", flush=True)
            
            # Get response from agent (now returns tuple with products)
            response, products_array = chat(user_input, user_id=user_id, thread_id=thread_id)
            
            # Print response (clear the "thinking" and print full response)
            print(f"\r🤖 LapBot: {response}\n")
            
            # Print products array if any products were returned
            if products_array:
                print("=" * 60)
                print("📦 PRODUCTS DATA (JSON Array for Frontend):")
                print("=" * 60)
                print(json.dumps(products_array, indent=2))
                print("=" * 60)
                print(f"Total products: {len(products_array)}")
                print()
            
        except KeyboardInterrupt:
            print("\n\n🤖 LapBot: Goodbye! Come back soon! 👋")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")
            print("Please try again.\n")


# ===========================================================
# ENTRY POINT
# ===========================================================
if __name__ == "__main__":
    main()