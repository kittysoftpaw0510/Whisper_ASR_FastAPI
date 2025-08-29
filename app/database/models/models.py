from sqlalchemy import Column, Integer, String

from app.utils.database.database_base import Base


# class Item(Base):
#     __tablename__ = "items"

#     id = Column(Integer, primary_key=True, index=True)
#     name = Column(String(255), index=True)  # Specify length for String
#     description = Column(String(255), index=True)  # Specify length for String


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(255), unique=True, index=True)  # Specify length for String
    hashed_password = Column(String(255))  # Specify length for String
