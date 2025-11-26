# db.py
from sqlalchemy import (
    create_engine, Column, Integer, String, Text,
    Boolean, DateTime
)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

# Use SQLite for now
engine = create_engine("sqlite:///laptops.db", echo=False)
Base = declarative_base()
SessionLocal = sessionmaker(bind=engine)


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)

    # *** GLOBAL CONSISTENT UNIQUE PRODUCT ID ***
    product_id = Column(String, unique=True, index=True)

    name = Column(String)
    price = Column(Integer)

    cpu = Column(String)
    ram = Column(Integer)
    storage = Column(Integer)
    gpu = Column(String)

    description = Column(Text)        # refined description
    raw_description = Column(Text)    # raw scraped description

    image_url = Column(String)
    product_url = Column(String)

    in_stock = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)
    print("✔ SQL Database initialized!")
