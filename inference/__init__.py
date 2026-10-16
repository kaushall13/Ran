"""Store request data, admission control, and deadline functions.

API means application programming interface.
The runtime APIs use one common service API.
The admission controller owns the service queue.
The engine owns token scheduling, batching, and cache allocation.

Flow: Caller imports package → Package initialized → Caller can import service modules
"""
