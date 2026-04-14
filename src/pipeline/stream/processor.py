import redis
import json
import asyncio
from loguru import logger
from datetime import datetime


class StreamProcessor:
    """Real-time stream processing using Redis pub/sub"""

    def __init__(self, host="localhost", port=6379, db=0):
        self.client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        self.pubsub = self.client.pubsub()
        logger.info(f"StreamProcessor connected to Redis at {host}:{port}")

    def publish(self, channel: str, data: dict):
        payload = json.dumps({**data, "timestamp": datetime.utcnow().isoformat()})
        self.client.publish(channel, payload)
        logger.debug(f"Published to {channel}: {payload}")

    def subscribe(self, channel: str):
        self.pubsub.subscribe(channel)
        logger.info(f"Subscribed to channel: {channel}")

    def listen(self):
        for message in self.pubsub.listen():
            if message["type"] == "message":
                yield json.loads(message["data"])

    def cache_set(self, key: str, value: dict, ttl: int = 300):
        self.client.setex(key, ttl, json.dumps(value))

    def cache_get(self, key: str):
        val = self.client.get(key)
        return json.loads(val) if val else None

    def close(self):
        self.pubsub.close()
        self.client.close()
        logger.info("StreamProcessor closed")