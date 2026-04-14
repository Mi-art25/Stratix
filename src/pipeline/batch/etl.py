import json
import pandas as pd
from loguru import logger
from datetime import datetime
from pathlib import Path


class BatchETL:
    """Batch ETL pipeline — Extract, Transform, Load using dbt + Airflow patterns"""

    def __init__(self, output_dir: str = "data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"BatchETL initialized — output: {self.output_dir}")

    def extract(self, source_fn, **kwargs) -> pd.DataFrame:
        logger.info(f"Extracting from {source_fn.__name__}")
        raw = source_fn(**kwargs)
        if isinstance(raw, list):
            return pd.DataFrame(raw)
        if isinstance(raw, dict):
            return pd.DataFrame([raw])
        return raw

    def transform(self, df: pd.DataFrame, steps: list = None) -> pd.DataFrame:
        logger.info(f"Transforming {len(df)} rows")
        df = df.dropna(how="all")
        df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]
        if steps:
            for step in steps:
                df = step(df)
        df["_loaded_at"] = datetime.utcnow().isoformat()
        return df

    def load(self, df: pd.DataFrame, table_name: str):
        path = self.output_dir / f"{table_name}.parquet"
        df.to_parquet(path, index=False)
        logger.info(f"Loaded {len(df)} rows to {path}")
        return path

    def run(self, source_fn, table_name: str, transform_steps=None, **kwargs):
        df = self.extract(source_fn, **kwargs)
        df = self.transform(df, steps=transform_steps)
        return self.load(df, table_name)