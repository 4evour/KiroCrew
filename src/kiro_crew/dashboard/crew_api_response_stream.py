"""The events of ``POST /v1/responses`` with ``stream: true``: rows in, events out.

No I/O here. :class:`Events` turns one turn's reply text, its tool calls and its
approvals, and its final ``Response``, into the Responses stream events
(``docs/request-for-change/rfc-crew-api.md``, section 3.3; ``ResponseStreamEvent`` in
the contract), each with its ``sequence_number``. The route in ``crew_api_responses.py``
writes them.

The turn's output is its items in turn order: one ``message`` item per run of text,
one ``mcp_call`` item per tool call and one ``mcp_approval_request`` item per approval.
A tool call or an approval ends the run of text before it, so the text after it is a
new ``message`` item. A call's item is added ``in_progress``
(``response.output_item.added``, then ``response.mcp_call.in_progress``) and done when
its result came (``response.mcp_call.completed``, then ``response.output_item.done``,
``completed``), or at the turn's end (``response.output_item.done`` alone,
``incomplete``). No event says a call failed: no frame says a call was refused.

The terminal event follows the JSON answer's status (:func:`terminal_event`), but its
``Response`` carries this stream's items, each message with the concatenation of its
redacted text deltas.
"""

from __future__ import annotations

import json
from typing import Any, Final

from kiro_crew.dashboard.openai_compat import _redact
from kiro_crew.security import StreamRedactor

#: The event that ends a stream, by the ``Response``'s status. The contract and the
#: ``openai`` client have no event for a stopped turn: it ends ``response.incomplete``
#: and the ``Response`` inside says ``cancelled``, as the JSON answer does.
_TERMINAL_EVENTS: Final = {
    "completed": "response.completed",
    "failed": "response.failed",
    "incomplete": "response.incomplete",
    "cancelled": "response.incomplete",
}

#: The kinds of a boundary between two pieces of reply text: a tool call, its result,
#: an approval, the end of a run of text (the next text is a new message item), and
#: the engine withdrawing the open run's text.
CALL: Final = "call"
RESULT: Final = "result"
ASK: Final = "ask"
CUT: Final = "cut"
DROP: Final = "drop"


def terminal_event(status: str) -> str:
    """The event type that ends the stream of a ``Response`` with *status*."""
    return _TERMINAL_EVENTS[status]


def encode(event: dict[str, Any]) -> bytes:
    """*event* as one SSE frame: its type on the ``event:`` line, the object as ``data:``."""
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def item_id(first: str, index: int, prefix: str = "msg_") -> str:
    """The id of the item at *index* of a turn whose first message item is *first*.

    A message at index 0 is *first* itself, so a turn that only replies has the one id
    it always had. Every other id is the first 24 hex digits of *first* and its last 8
    XOR the index, so no two places share an id. No hash: this module is imported where
    OpenSSL must not load.
    """
    if index == 0 and prefix == "msg_":
        return first
    return f"{prefix}{first[4:28]}{int(first[28:36] or '0', 16) ^ index:08x}"


def mcp_call(item: str, fields: dict[str, str]) -> dict[str, Any]:
    """A running tool call's item: *fields* are its ``server_label``, ``name`` and
    ``arguments``, as the caller may see them."""
    return {
        "type": "mcp_call",
        "id": item,
        "status": "in_progress",
        "server_label": fields["server_label"],
        "name": fields["name"],
        "arguments": fields["arguments"],
        "output": None,
        "error": None,
    }


class Events:
    """One response's stream events, in order. Its first message item is *item_id*.

    Each item's id is :func:`item_id` of its place.

    :attr:`deltas` is the text of each delta made so far. The response's record keeps
    those of a stream of the reply alone, and :func:`rebuilt` makes that stream's events
    again from them.
    """

    def __init__(self, item_id: str) -> None:
        self._first = item_id
        #: The id of the open message item.
        self._message_id = ""
        self._sequence = 0
        self._redactor = StreamRedactor(_redact)
        #: The text of the open message item.
        self._sent = ""
        self._open = False
        #: A cut came: the next text opens a new message item.
        self._cut = False
        #: The message items a call or an approval closed in the open segment (since
        #: the last cut): the engine withdraws the whole segment, so a drop takes them
        #: out of the output too.
        self._segment: list[str] = []
        #: The ``output_index`` the next item takes.
        self._index = 0
        #: The items so far in ``output_index`` order; the open message is not one yet.
        self._items: list[dict[str, Any]] = []
        #: Per running tool call id, its ``output_index`` and its item.
        self._calls: dict[str, tuple[int, dict[str, Any]]] = {}
        #: The tool call ids whose result came.
        self._done: set[str] = set()
        #: The text of each delta made so far, in order.
        self.deltas: list[str] = []

    @property
    def text_sent(self) -> str:
        """The text the deltas of the open message item have carried so far."""
        return self._sent

    @property
    def items(self) -> list[dict[str, Any]]:
        """The items so far, as a turn cut short here ends them: the open message with
        the text it has carried, and each running call ``incomplete``."""
        running = {item["id"] for _index, item in self._calls.values()}
        items = [
            {**item, "status": "incomplete"} if item["id"] in running else dict(item)
            for item in self._items
        ]
        if self._open:
            items.append(self._message("incomplete", [self._part(self._sent)]))
        return items

    def _event(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {"type": kind, "sequence_number": self._sequence, **fields}
        self._sequence += 1
        return event

    def _part(self, text: str) -> dict[str, Any]:
        return {"type": "output_text", "text": text, "annotations": []}

    def _id(self, prefix: str) -> str:
        """The id of the item taking the next place."""
        return item_id(self._first, self._index, prefix)

    def _message(self, status: str, content: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "type": "message",
            "id": self._message_id,
            "role": "assistant",
            "status": status,
            "content": content,
        }

    def _at(self) -> dict[str, Any]:
        return {
            "item_id": self._message_id,
            "output_index": self._index,
            "content_index": 0,
        }

    def _delta(self, delta: str) -> list[dict[str, Any]]:
        """Emit safe text, opening the item first."""
        if not delta:
            return []
        events = []
        if not self._open:
            self._open = True
            self._message_id = self._id("msg_")
            events = [
                self._event(
                    "response.output_item.added",
                    output_index=self._index,
                    item=self._message("in_progress", []),
                ),
                self._event("response.content_part.added", **self._at(), part=self._part("")),
            ]
        self._sent += delta
        self.deltas.append(delta)
        return [*events, self._event("response.output_text.delta", **self._at(), delta=delta)]

    def _close_text(self, status: str, *, kept: bool = True) -> list[dict[str, Any]]:
        """End the open message item as *status*. An item not *kept* is sent ended and
        left out of the output."""
        self._cut = False
        if not self._open:
            return []
        part = self._part(self._sent)
        closed = self._message(status, [part])
        events = [
            self._event("response.output_text.done", **self._at(), text=self._sent),
            self._event("response.content_part.done", **self._at(), part=part),
            self._event("response.output_item.done", output_index=self._index, item=closed),
        ]
        if kept:
            self._items.append(closed)
        self._index += 1
        self._sent, self._open = "", False
        return events

    def _boundary(self) -> list[dict[str, Any]]:
        """Send the text held back and end the open message: a call or an approval
        comes after the text before it. With a cut pending the open message is the
        segment that ended; otherwise it is the open segment's, which a drop withdraws."""
        events = self._delta(self._redactor.flush())
        in_segment = self._open and not self._cut
        closed = self._message_id
        events += self._close_text("completed")
        if in_segment:
            self._segment.append(closed)
        return events

    @property
    def cut_pending(self) -> bool:
        """Whether a cut came and no text opened a new message item since."""
        return self._cut

    def split(self) -> list[dict[str, Any]]:
        """After a cut, end the open message before the next text of a new segment."""
        if not self._cut:
            return []
        events = self._delta(self._redactor.flush())
        return events + self._close_text("completed")

    def delta(self, text: str) -> list[dict[str, Any]]:
        """The events of one delta whose *text* the redactor has already passed."""
        return self._delta(text)

    def cut(self) -> list[dict[str, Any]]:
        """The segment ended: the held text goes to the open item, and the next text
        of a new segment is a new message item (:meth:`split`). Text given back to the
        segment that ended (:meth:`back`) still goes to the open item."""
        events = self._delta(self._redactor.flush())
        self._cut = True
        self._segment = []
        return events

    def drop(self) -> list[dict[str, Any]]:
        """The engine withdrew the open segment's text: the item it has open ends
        ``incomplete``, and it and the segment's items a call closed are left out of
        the output. With a cut pending there is nothing to withdraw: the segment that
        ended stays."""
        if self._cut:
            return []
        self._redactor = StreamRedactor(_redact)
        withdrawn = set(self._segment)
        self._items = [item for item in self._items if item.get("id") not in withdrawn]
        self._segment = []
        return self._close_text("incomplete", kept=False)

    def start(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        """The two events that open a stream; *response* is the turn still running."""
        return [
            self._event("response.created", response=response),
            self._event("response.in_progress", response=response),
        ]

    def text(self, content: str) -> list[dict[str, Any]]:
        """Feed reply text through the stream redactor; emit only its safe prefix."""
        if not content:
            return []
        return self.split() + self._delta(self._redactor.feed(content))

    def back(self, content: str) -> list[dict[str, Any]]:
        """Text given back to the run it was cut from: it stays in the open item,
        after a cut too, as the chat keeps it in that row."""
        return self._delta(self._redactor.feed(content)) if content else []

    def call(self, call: str, fields: dict[str, str]) -> list[dict[str, Any]]:
        """Tool call *call* opened, or a later frame named its *fields* anew: a refined
        call shows its new fields when it is done."""
        if call in self._done:
            return []
        if call in self._calls:
            self._calls[call][1].update(fields)
            return []
        events = self._boundary()
        item = mcp_call(self._id("mcp_"), fields)
        self._calls[call] = (self._index, item)
        self._items.append(item)
        events += [
            self._event("response.output_item.added", output_index=self._index, item=dict(item)),
            self._event(
                "response.mcp_call.in_progress", item_id=item["id"], output_index=self._index
            ),
        ]
        self._index += 1
        return events

    def result(self, call: str, output: str | None) -> list[dict[str, Any]]:
        """Tool call *call* ended with *output*. A call never opened is not one."""
        if call not in self._calls:
            return []
        index, item = self._calls.pop(call)
        self._done.add(call)
        item.update(status="completed", output=output)
        return [
            self._event("response.mcp_call.completed", item_id=item["id"], output_index=index),
            self._event("response.output_item.done", output_index=index, item=dict(item)),
        ]

    def ask(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        """An approval the turn raised: its ``mcp_approval_request`` *item*."""
        events = self._boundary()
        self._items.append(dict(item))
        events += [
            self._event("response.output_item.added", output_index=self._index, item=dict(item)),
            self._event("response.output_item.done", output_index=self._index, item=dict(item)),
        ]
        self._index += 1
        return events

    def end(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        """Flush held text and close with exactly the items the stream sent."""
        events = self._delta(self._redactor.flush())
        if self._open:
            # The last message ends as the JSON answer's item of the same id does, else
            # as the turn did. A failed JSON answer has no item; its stream still closes
            # the opened item.
            same = [i for i in response["output"] if i.get("id") == self._message_id]
            if same:
                status = same[0]["status"]
            else:
                status = "completed" if response["status"] == "completed" else "incomplete"
            events += self._close_text(status)
        # A call whose result never came ended with the turn.
        for call in list(self._calls):
            index, item = self._calls.pop(call)
            item["status"] = "incomplete"
            events.append(
                self._event("response.output_item.done", output_index=index, item=dict(item))
            )
        response = {**response, "output": list(self._items)}
        return [*events, self._event(terminal_event(response["status"]), response=response)]

    def error(self, message: str) -> list[dict[str, Any]]:
        """The event for a turn that could not be run; the stream closes after it."""
        return [self._event("error", code="internal_error", message=message, param=None)]


def opening(response: dict[str, Any]) -> list[dict[str, Any]]:
    """The two events that open the stream of *response*, a turn still running."""
    return Events("").start(response)


def rebuilt(response: dict[str, Any], stream: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The stream events of a turn that ended, made from its kept *response*, whose
    output is its reply alone (``crew_api_responses._Answering.kept``).

    *stream* is what the record keeps of a turn that was answered as a stream: the
    text of each delta, the message item's id, and whether the stream closed on an
    ``error`` event. With it the events are the ones that stream sent of its reply.
    Without it the turn was answered as JSON, or what the record kept of its stream is
    not used, and the events are the ones a stream would have sent had the engine
    given the whole reply at once.

    Either way the text is sent as it stands in *response*, which the caller has
    redacted. It is not passed through the stream's redactor again, so the stream
    closes on *response* itself, the object a JSON read answers.
    """
    output = response["output"]
    running = {
        **response,
        "status": "in_progress",
        "output": [],
        "error": None,
        "incomplete_details": None,
    }
    if stream is None:
        events = Events(output[0]["id"] if output else "")
        made = events.start(running)
        if output:
            made += events.delta(output[0]["content"][0]["text"])
        return made + events.end(response)
    events = Events(stream["item_id"])
    made = events.start(running)
    for text in stream["deltas"]:
        made += events.delta(text)
    if stream["error"]:
        return made + events.error(response["error"]["message"])
    return made + events.end(response)
