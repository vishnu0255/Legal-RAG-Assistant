import os
import json
import hashlib
import redis


REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://127.0.0.1:6379/0"
)

redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True
)

def create_response_cache_key(cache_version,question):
    #Without normalization, these requests would produce different hashes:
    normalized = (
        cache_version + "|" + (question.strip().lower())
    )

    digest = hashlib.sha256(
        normalized.encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        f"rag:response:{digest}"
    )

def get_cache(key):
    try:
        value = redis_client.get(key)

        if value is None:
            return None

        return json.loads(value)

    except redis.RedisError:
        return None


def set_cache(key,value,ttl=300):
    try:
        redis_client.setex(key,ttl,json.dumps(value))
    except redis.RedisError:
        pass