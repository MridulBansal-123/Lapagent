from sqlalchemy import create_engine, Column, String, Integer, Float, Boolean, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "sqlite:///./laptops.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String, unique=True, index=True)
    name = Column(String)
    price = Column(Float)
    cpu = Column(String)
    ram = Column(String)
    storage = Column(String)
    gpu = Column(String)
    description = Column(Text)
    raw_description = Column(Text)
    image_url = Column(String)
    product_url = Column(String)
    in_stock = Column(Boolean, default=True)


class Order(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    order_id = Column(String, unique=True, index=True)
    user_id = Column(String)
    product_id = Column(String)
    quantity = Column(Integer, default=1)
    status = Column(String, default="pending")
    total_price = Column(Float)
    created_at = Column(String)


class Cart(Base):
    __tablename__ = "cart"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, index=True)
    product_id = Column(String)
    quantity = Column(Integer, default=1)


# Create all tables
Base.metadata.create_all(bind=engine)

print("✅ Database tables created!")