#!/usr/bin/env python3
import os
import csv
import logging
import pandas as pd
from sqlalchemy import create_engine, text

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "students.db")
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "student_data.csv")

def get_engine():
    db_url = f"sqlite:///{DB_PATH}"
    logger.info(f"Connecting to database at {db_url}")
    return create_engine(db_url)

def initialize_database():
    """
    Reads schema.sql and runs it to create the necessary tables and indexes.
    """
    if not os.path.exists(SCHEMA_PATH):
        logger.error(f"Schema file not found at {SCHEMA_PATH}")
        return False
        
    engine = get_engine()
    
    try:
        with open(SCHEMA_PATH, 'r') as f:
            schema_sql = f.read()
            
        with engine.begin() as conn:
            # Execute schema statement by statement
            # SQLite allows executing multiple statements, but let's split on semicolon just in case
            statements = [s.strip() for s in schema_sql.split(";") if s.strip()]
            for stmt in statements:
                conn.execute(text(stmt))
                
        logger.info("Database schema initialized successfully.")
        return True
    except Exception as e:
        logger.error(f"Error initializing database schema: {e}", exc_info=True)
        return False

def load_csv_data():
    """
    Loads data from the synthetic CSV into the database.
    """
    if not os.path.exists(CSV_PATH):
        logger.error(f"CSV data file not found at {CSV_PATH}. Make sure to generate it first.")
        return False
        
    engine = get_engine()
    
    try:
        df = pd.read_csv(CSV_PATH)
        logger.info(f"Loaded {len(df)} records from CSV.")
        
        # Check if table already has data to avoid duplicates
        with engine.connect() as conn:
            result = conn.execute(text("SELECT COUNT(*) FROM students"))
            count = result.scalar()
            if count > 0:
                logger.info(f"Database already has {count} records. Clearing table to reload fresh data...")
                conn.execute(text("DELETE FROM students"))
        
        # Write to SQLite
        # We specify index=False because student_id is one of the columns
        df.to_sql("students", con=engine, if_exists="append", index=False)
        logger.info("CSV data loaded into 'students' table successfully.")
        return True
    except Exception as e:
        logger.error(f"Error loading CSV data into database: {e}", exc_info=True)
        return False

def main():
    if initialize_database():
        load_csv_data()

if __name__ == "__main__":
    main()
