"""Convert engine streams to complete server-sent events (SSE).
The transport joins byte fragments into lines. This parser joins data lines into events.
Require an end marker before normal completion. A chunk can contain several tokens.

Flow: Transport supplies complete lines → Join event data lines → Parse event payload →
Yield StreamEvent → Encode response or collect text
If data fails: Raise StreamError
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import AsyncIterator
from typing import Any


class StreamError(Exception):
    """Report invalid stream data or an upstream error event.

    Flow: Malformed data or engine error detected → Caller creates exception → Caller raises
    exception → Service reports stream failure
    """


@dataclass(frozen=True)
class StreamEvent:
    """Store one event type and its data.

    Flow: Caller supplies data, type, and end state → Store event fields → Consumer reads or
    encodes event
    """

    data: dict[str, Any] | None = None
    event: str = "message"
    done: bool = False


def _parse(data: list[str], event: str) -> StreamEvent:
    """Convert joined data lines to an event. Reject invalid structured data.

    Flow: Data lines received → Join lines → Check end marker → Read structured payload → Check
    object type → Return event
    If end marker matches: Return completed event
    If payload fails: Raise StreamError
    """
    value = "\n".join(data)
    if value.strip() == "[DONE]":
        return StreamEvent(done=True)
    try:
        payload = json.loads(value)
    except (ValueError, TypeError) as error:
        raise StreamError("invalid engine event") from error
    if not isinstance(payload, dict):
        raise StreamError("engine event must contain an object")
    return StreamEvent(payload, event)


async def decode_events(lines: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
    """Join data lines into events. Ignore comments. Reject streams without an end marker.

    Flow: Lines arrive → Ignore comments and collect data → Join fields at event boundary →
    Parse and yield event → Stop at end marker
    If input ends without marker: Parse final pending data → Raise StreamError unless it
    supplies the marker
    """
    data: list[str] = []
    event = "message"
    async for line in lines:
        line = line.rstrip("\r\n")
        if not line:
            if data:
                parsed = _parse(data, event)
                yield parsed
                if parsed.done:
                    return
            data, event = [], "message"
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif line.startswith("event:"):
            event = line[6:].strip()
    if data:
        parsed = _parse(data, event)
        yield parsed
        if parsed.done:
            return
    raise StreamError("engine stream ended without [DONE]")


def encode_event(event: StreamEvent) -> bytes:
    """Encode one complete event for the response stream.

    Flow: Event received → Check completion state → Encode end marker or event data → Return
    response bytes
    """
    if event.done:
        return b"data: [DONE]\n\n"
    return f"event: {event.event}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n".encode()


async def collect_text(events: AsyncIterator[StreamEvent]) -> dict[str, Any]:
    """Collect normalized text and usage events. Raise an error for a failed stream.

    Flow: Events arrive → Reject error event → Collect text parts → Preserve latest usage data →
    Join text → Return text and usage
    """
    parts, usage = [], None
    async for event in events:
        if event.event == "error":
            raise StreamError(str(event.data))
        if event.data:
            parts.append(event.data.get("text", ""))
            if "usage" in event.data:
                usage = event.data["usage"]
    return {"text": "".join(parts), "usage": usage}
