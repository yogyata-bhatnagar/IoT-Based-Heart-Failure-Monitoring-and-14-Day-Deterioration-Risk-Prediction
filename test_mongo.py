import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
MONGO_URI = os.environ.get('MONGO_URI')
if not MONGO_URI:
    raise RuntimeError('MONGO_URI not set. Copy .env.example to .env and fill in your credentials.')

client = MongoClient(MONGO_URI)

try:
    client.admin.command('ping')
    print("MongoDB connected successfully!")
except Exception as e:
    print("Connection failed:", e)
finally:
    client.close()