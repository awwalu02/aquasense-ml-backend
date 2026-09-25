import os
from database import init_db

if __name__ == "__main__":
    print(f"Running database migrations for: {os.getenv('DATABASE_URL', 'default SQLite')}")
    init_db()
    print("Database tables created successfully!")
