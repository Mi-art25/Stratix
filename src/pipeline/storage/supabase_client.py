import os
from supabase import create_client, Client
from loguru import logger
from dotenv import load_dotenv
import pandas as pd

load_dotenv()


class SupabaseStorage:
    """Supabase time-series storage client (free 500MB tier)"""

    def __init__(self):
        url  = os.getenv("SUPABASE_URL", "")
        key  = os.getenv("SUPABASE_KEY", "")
        if not url or not key:
            logger.warning("SUPABASE_URL or SUPABASE_KEY not set — storage disabled")
            self.client = None
        else:
            self.client: Client = create_client(url, key)
            logger.info("SupabaseStorage connected")

    def insert(self, table: str, data: dict):
        if not self.client:
            logger.warning("Supabase not configured, skipping insert")
            return None
        res = self.client.table(table).insert(data).execute()
        logger.debug(f"Inserted into {table}: {data}")
        return res

    def insert_many(self, table: str, rows: list[dict]):
        if not self.client:
            logger.warning("Supabase not configured, skipping insert")
            return None
        res = self.client.table(table).insert(rows).execute()
        logger.info(f"Inserted {len(rows)} rows into {table}")
        return res

    def query(self, table: str, filters: dict = None) -> list:
        if not self.client:
            return []
        q = self.client.table(table).select("*")
        if filters:
            for col, val in filters.items():
                q = q.eq(col, val)
        res = q.execute()
        return res.data

    def dataframe_to_table(self, df: pd.DataFrame, table: str):
        rows = df.to_dict(orient="records")
        return self.insert_many(table, rows)