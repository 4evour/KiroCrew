"""A Bot's own goal and milestone changes, applied without a card when its owner allows it.

The owner lists, per Bot, the ``kirocrew-mate`` requests that need no card:
``agents.<name>.self_apply``, values from
:data:`kiro_crew.config.sections_agent_fields.SELF_APPLY_REQUESTS` only (``goal``,
``key_results``). Empty, the default, keeps every request a card the owner presses.

* **Who sets it.** The owner, in ``config.json`` (or ``config.local.json``), which
  a Bot's sandbox cannot write. No route, change card kind or ``kirocrew-mate``
  request writes the setting, so a Bot cannot ask for it either.
* **What happens.** :func:`propose_and_apply` runs from
  ``POST /api/member/self/propose`` (:mod:`handlers.member_self`) after the
  caller is known to be the Bot's own thread. The card is proposed exactly as
  before; then, in a turn nobody sent (a Heartbeat or check-in turn; a turn
  the owner sent keeps its card), when the request is listed and the organisation policy leaves
  ``capabilities.bot_self_apply`` on, the gateway applies the card's first step
  itself: one critical SEL row first, then the write through the same function,
  lock and compare-and-set the owner's goal routes use
  (:func:`handlers.member_goals.locked_goal_write`). No owner request is made or
  imitated. The card is then stored ``applied`` with ``self_applied: true`` and the
  Undo the card would have had, so the owner takes it back from the chat the same
  way, after a restart too. A goal card's Heartbeat step is never run: turning a
  Heartbeat on spends credits and stays the owner's choice. Only new text for a
  goal the Bot already has is applied; a goal it adds stays a card, because
  undoing an addition deletes the goal and would take it off milestones linked
  to it since.
* **Falls back to the card.** An audit row that cannot be written, a card someone
  else is already applying, a record changed since the card was built, or a write
  that is refused leaves the card pending for the owner, as it is today.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from aiohttp import web

from kiro_crew import change_card_catalog as catalog
from kiro_crew import member_goals
from kiro_crew.change_card_catalog_plans import GOAL_HEARTBEAT_FIELD
from kiro_crew.config.loader import KiroCrewConfig
from kiro_crew.config.sections_agent_fields import SELF_APPLY_REQUESTS, clean_self_apply

logger = logging.getLogger(__name__)

#: The audited operation of a change a Bot applied to itself.
OP_SELF_APPLY = "member.self_apply"
#: The organisation policy row that can turn every Bot's self-apply off.
POLICY_SCOPE = "capabilities.bot_self_apply"
#: What the Bot hears once its change is made.
APPLIED_NEXT = (
    "This change is already made: your owner lets you make it without asking. The "
    "owner sees it in this chat with an Undo. Say in one short line what you changed; "
    "do not offer to undo it yourself."
)
#: What the Bot hears when the change is made but the gateway could not confirm it
#: when it read the record back (another edit, or a failed read), so the card keeps
#: no Undo: an Undo then could erase a newer edit.
NO_UNDO_NEXT = (
    "This change is saved, but it has no Undo in the chat. Say in one short line what "
    "you changed."
)
#: Added to the Bot's reply after a goal it applied while its Heartbeat is off and the
#: owner never answered the offer: the Heartbeat is offered in plain words when a goal
#: is saved, in this same turn (no extra turn is started), and stays the owner's choice.
HEARTBEAT_ASK = (
    " Your Heartbeat is off: in this same reply, ask your owner in one plain line "
    "whether to turn it on so you keep working on this goal by yourself (each run uses "
    "credits). Do not turn it on yourself."
)


def _heartbeat_unanswered(member: str) -> bool:
    """Whether *member*'s Heartbeat is off and its offer never answered. File IO."""
    from kiro_crew import members as members_mod

    try:
        rec = member_goals.read_goals(members_mod.member_slug(member), member)
    except Exception:
        return False
    return not (rec.get("schedules") or {}).get(member_goals.CADENCE_HEARTBEAT) and (
        rec.get("heartbeat_offer") not in member_goals.HEARTBEAT_OFFER_ANSWERS
    )


#: What the Bot hears when the owner pressed Undo before this reply was sent.
UNDONE_NEXT = (
    "This change was made, and your owner already took it back with Undo. Say so in "
    "one short line, and do not make it again unless they ask."
)
#: What the Bot hears when the change is made but its card could not be saved.
UNRECORDED_NEXT = (
    "This change is made, but Kiro Crew could not save its card, so it has no Undo in "
    "the chat. Tell your owner in one line what you changed and that it cannot be "
    "undone from the chat."
)


def _deny(status: int, code: str, message: str) -> web.Response:
    return web.json_response({"error": message, "code": code}, status=status)


def policy_allows_self_apply(session_key: str = "", agent: str = "") -> bool:
    """Whether the policy leaves Bot self-apply on for this caller. Fails closed.

    Every answer, allowed or denied, is a governance row in the security log
    (``vet_and_audit``), so a change the policy sent back to the owner's card is
    told apart from a Bot that was never allowed one.
    """
    try:
        from kiro_crew.platform.governance_profiles import vet_and_audit

        decision = vet_and_audit(
            POLICY_SCOPE,
            "",
            session_key=session_key,
            tool_name=OP_SELF_APPLY,
            agent=agent,
            log_warning=False,
            fail_closed=True,
        )
        return bool(getattr(decision, "permitted", False))
    except Exception:
        logger.warning("could not read the %s policy; asking the owner", POLICY_SCOPE)
        return False


def _listed_now(member: str, request_name: str) -> bool:
    """:func:`listed` from a fresh read of the config files. File IO."""
    from kiro_crew.config.loader import _invalidate_config_cache

    _invalidate_config_cache()
    return listed(KiroCrewConfig.load(), member, request_name)


def listed(cfg: KiroCrewConfig, member: str, request_name: str) -> bool:
    """Whether *member*'s owner lets it make *request_name* without a card.

    A config file the load could not read is no grant: ``config.local.json`` may be
    where the owner took it back.
    """
    if getattr(cfg, "_base_unreadable", False) or getattr(cfg, "_overlay_unreadable", False):
        return False
    entry = cfg.agents.get(member)
    kept, _dropped = clean_self_apply(getattr(entry, "self_apply", None))
    return request_name in kept


# ── the Bot's own change ──


def _audit_row(
    sk: str, member: str, public: dict[str, Any], request_name: str, unattended: bool
) -> dict[str, Any]:
    return {
        "session_key": sk,
        "agent": member,
        "source": "dashboard",
        "tool_name": OP_SELF_APPLY,
        "resources": f"/api/cards/{public.get('id') or ''} {public.get('kind') or ''}",
        "metadata": {
            "reason": "self_apply",
            "member": member,
            "request": request_name,
            "card_id": public.get("id"),
            "kind": public.get("kind"),
            # The change lines the card shows the owner: what was there and what is
            # now. Not the goal card's Heartbeat row: that step never runs here.
            "changes": [
                c
                for c in public.get("changes") or []
                if not (isinstance(c, dict) and c.get("field") == GOAL_HEARTBEAT_FIELD)
            ],
            "turn": "unattended" if unattended else "user",
        },
    }


class _CardUnsaved(Exception):
    """A card handed back to the owner could not be saved as pending; nothing was written."""


class _NotAllowedNow(Exception):
    """The owner's list or the policy does not allow the change when read under the lock."""


def _still_allowed(sk: str, member: str, request_name: str) -> None:
    """Raise :class:`_NotAllowedNow` unless *member* may still make *request_name*. File IO.

    *sk* is the verified caller's session, so the policy is read for the same
    caller as the checks before the lock.
    """
    if not (_listed_now(member, request_name) and policy_allows_self_apply(sk, member)):
        raise _NotAllowedNow(request_name)


def _unchanged_now(card: dict[str, Any], member: str) -> None:
    """Refuse the write when the goal record reads other than the card's preview.

    Run under the goal writer's lock, right before the commit. The write's own
    ``expected`` accepts the scrubbed form an owner page shows, so an owner edit of
    only a hidden part would pass it; the raw preview (``cards._goal_state``) does not.
    """
    from kiro_crew.dashboard import change_cards as cards
    from kiro_crew.dashboard.handlers import change_cards as card_routes

    try:
        now = cards._goal_state(member, card["kind"])
    except catalog.CardCatalogError as exc:
        # Unreadable now: nothing is written, and the card waits for the owner.
        raise member_goals.GoalError(exc.code, "the goals cannot be read now") from None
    if not card_routes.unchanged_since_preview(card, now):
        raise member_goals.GoalError(
            "changed_since_preview", "the goals were changed since this was shown"
        )


def _left_state(card: dict[str, Any], member: str) -> Any:
    """What the write left, read under the goal writer's lock; ``{}`` when unreadable.

    The card's Undo compares against it, so it is the record this write made, never a
    later owner edit (``handlers.change_cards.read_after`` reads the same state).
    """
    from kiro_crew.dashboard import change_cards as cards

    try:
        return cards._goal_state(member, card["kind"])
    except Exception:
        logger.debug("post-apply read failed for card %s", card["id"], exc_info=True)
        return {}


async def _write_step(
    state: Any,
    cfg: KiroCrewConfig,
    kind: str,
    slug: str,
    member: str,
    body: dict[str, Any],
    request_name: str,
    sk: str,
    card: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, Any]:
    """Run the card's first step's write itself. ``(route-shaped answer, replaced, left)``.

    *left* is :func:`_left_state`, read under the same lock as the write.

    The same write the owner's goal routes make for that body, through the same
    lock and compare-and-set. Raises what :func:`member_goals_routes.locked_goal_write`
    raises.
    """
    from kiro_crew.dashboard.handlers import member_goals as goal_routes

    saved: dict[str, Any] = {}

    if kind == catalog.KIND_CREWMATE_GOAL:

        def fn(s: str, m: str) -> dict[str, Any]:
            # Read again under the goal writer's lock, right before the commit.
            _still_allowed(sk, m, request_name)
            _unchanged_now(card, m)
            # Never ``heartbeat_offer``: that is the owner's answer to the card's
            # Heartbeat checkbox, which nobody gave.
            result = member_goals.set_goal(
                s,
                m,
                body["long_term"],
                by=member_goals.BY_CREWMATE,
                goal_id=body.get("goal_id"),
                expected=body.get("expected"),
            )
            saved.update(goal_id=result["goal_id"], before=result["before"], after=result["after"])
            saved["left"] = _left_state(card, m)
            return result["record"]

        await goal_routes.locked_goal_write(state, slug, member, cfg, fn)
        return {k: saved[k] for k in ("goal_id", "before", "after")}, None, saved["left"]

    def fn_kr(s: str, m: str) -> dict[str, Any]:
        _still_allowed(sk, m, request_name)
        _unchanged_now(card, m)
        result = member_goals.set_key_results(
            s,
            m,
            body["items"],
            expected=body.get("expected"),
            expected_ids=body.get("expected_ids"),
            expected_links=body.get("expected_links"),
        )
        saved["before"] = result["before"]
        saved["left"] = _left_state(card, m)
        return result["record"]

    rec = await goal_routes.locked_goal_write(state, slug, member, cfg, fn_kr)
    return {"key_results": rec.get("key_results") or []}, saved.get("before"), saved["left"]


async def _apply(
    request: web.Request,
    public: dict[str, Any],
    *,
    sk: str,
    member: str,
    request_name: str,
    unattended: bool,
) -> dict[str, Any] | None:
    """Apply the just-proposed card *public* for its Bot; its new public record, or ``None``.

    ``None`` leaves the card as proposed, for the owner. A record carrying
    ``checkpoint_failed: true`` was written but its card could not be saved.
    """
    from kiro_crew import members as members_mod
    from kiro_crew.dashboard import change_cards as cards
    from kiro_crew.dashboard.handlers import change_cards as card_routes
    from kiro_crew.dashboard.handlers import member_goals as goal_routes
    from kiro_crew.dashboard.handlers.members import _member_names_for_slug
    from kiro_crew.sel import sel

    state = request.app["state"]
    store = cards.card_store_for(state)
    try:
        rec = store.get(public.get("id"))
    except cards.CardError:
        return None
    kind = rec["kind"]
    plan = (rec.get("plan") or {}).get("apply") or []
    before = rec.get("before")
    slug = str(before.get("slug") or "") if isinstance(before, dict) else ""
    if (
        not plan
        or not slug
        or rec["status"] != cards.STATUS_PENDING
        or rec["revision"] != public.get("revision")
    ):
        # An owner already acting on it, or a card edited since it was raised,
        # is the owner's card.
        return None
    cfg = await asyncio.to_thread(KiroCrewConfig.load)
    if (
        _member_names_for_slug(cfg, slug) != [member]
        or members_mod.member_slug(member, cfg) != slug
    ):
        # Several Bots share this name: the owner's goal routes refuse the write too.
        return None
    # Audit-or-ask: nobody sees this change happen, so its record comes first. A
    # critical row is written and flushed now, so it is written off the loop.
    row = _audit_row(sk, member, public, request_name, unattended)
    try:
        await asyncio.to_thread(
            lambda: sel().log_tool_invocation(**row, outcome="self_apply_started", critical=True)
        )
    except Exception:  # noqa: BLE001 - an unrecorded change is left to the owner's card
        logger.warning("a Bot's own change could not be recorded; leaving it as a card")
        return None
    if rec["status"] != cards.STATUS_PENDING or rec.get("inflight"):
        # The owner acted on the card during the audit write: it is theirs.
        await _not_applied(row, "owner_acted")
        return None
    revert = store.snapshot(rec)
    try:
        # The revision the Bot's proposal produced: an owner's edit since then is
        # refused here (``stale_revision``) and the card stays theirs.
        admitted = store.begin_step(
            rec, revision=public.get("revision"), op=catalog.OP_APPLY, index=0
        )
    except cards.CardError:
        await _not_applied(row, "card_busy")
        return None
    if admitted.get("replay") or not isinstance(admitted.get("step"), dict):
        # Nothing was admitted (the card is already past its Apply): never restore
        # a snapshot over what the owner did with it.
        await _not_applied(row, "owner_acted")
        return None

    async def back_to_card(code: str) -> None:
        # Nothing was written: the card waits for the owner as it would have.
        # Persist-before-you-publish: the pending card is on disk before memory shows
        # it, so no owner press acts on a pending state that was never saved.
        try:
            await store.save_restored(rec, revert)
        except cards.CardError:
            # Disk and memory both still hold the admission, so nobody reads the
            # card as pending. The Bot hears it (:class:`_CardUnsaved`).
            logger.warning("card %s could not be saved back as pending", rec["id"])
            await _not_applied(row, code)
            raise _CardUnsaved(rec["id"]) from None
        # Owner views were told it runs: they hear it waits for them again.
        await card_routes.send_card_update(state, store.public(rec))
        await _not_applied(row, code)

    try:
        # The same check the card hook makes before an Apply's first write.
        current = await cards.read_state(kind, rec["params"], [], state=state, app=request.app)
        if not card_routes.unchanged_since_preview(rec, current):
            await back_to_card("changed_since_preview")
            return None
        # Persist-before-you-publish: the admission is on disk before the write,
        # and every owner view learns it runs, so none offers a press over it.
        await store.flush(strict=True)
        await card_routes.send_card_update(state, store.public(rec))
    except (cards.CardError, catalog.CardCatalogError) as exc:
        await back_to_card(exc.code)
        return None
    # The owner may have taken the permission back, or the policy turned it off,
    # while this card was raised and audited: read both again just before the write.
    try:
        allowed = await asyncio.to_thread(_listed_now, member, request_name) and (
            await asyncio.to_thread(policy_allows_self_apply, sk, member)
        )
    except Exception:
        await back_to_card("config_unreadable")
        return None
    if not allowed:
        await back_to_card("not_allowed_now")
        return None
    body = (admitted.get("step") or {}).get("body")
    try:
        cfg = await asyncio.to_thread(KiroCrewConfig.load)
    except Exception:
        await back_to_card("config_unreadable")
        return None
    if not isinstance(body, dict):
        await back_to_card("invalid_step")
        return None
    try:
        data, replaced, after = await _write_step(
            state, cfg, kind, slug, member, body, request_name, sk, rec
        )
    except _NotAllowedNow:
        await back_to_card("not_allowed_now")
        return None
    except member_goals.GoalError as exc:
        await back_to_card(exc.code)
        return None
    except (member_goals.GoalsUnreadable, OSError):
        logger.warning("a Bot's own goal write failed for %r", slug, exc_info=True)
        await back_to_card("goals_write_failed")
        return None
    except goal_routes.ScheduleFailed:
        await back_to_card("schedule_failed")
        return None
    except BaseException:
        # Cut off after the write may have started: never replayed, never pending.
        await card_routes._settle_cut_off(request, rec)
        raise
    # *after* was read under the write's own lock, so an owner edit saved since never
    # becomes the Undo's baseline. The step's record and the card's completion
    # follow with no await in between: a save another card makes meanwhile never
    # stores this card half-recorded.
    card_routes.record_step_result(
        store, rec, op=catalog.OP_APPLY, index=0, data=data, pre_write=replaced
    )
    rec["self_applied"] = True
    # Only the first step ran (a goal card's Heartbeat step is the owner's), so the
    # card is complete here, with the Undo of exactly that write.
    await card_routes._complete(request, rec, partial=False, after=after)
    unrecorded = await card_routes._publish_committed(request, rec)
    try:
        await asyncio.to_thread(
            lambda: sel().log_tool_invocation(
                **row, outcome="self_applied" if unrecorded is None else "self_applied_unrecorded"
            )
        )
    except Exception:  # noqa: BLE001 - the first row already names the change
        logger.warning("a Bot's own change was made but its second audit row was not written")
    if unrecorded is not None:
        logger.warning("a Bot's own change on card %s could not be saved", rec["id"])
        return {**store.public(rec), "checkpoint_failed": True}
    await card_routes._expire_made(state, rec["slot_key"], kind, rec["params"])
    return store.public(rec)


async def _not_applied(row: dict[str, Any], code: str) -> None:
    """The second row of a change the first row named that went to the owner's card."""
    from kiro_crew.sel import sel

    try:
        await asyncio.to_thread(
            lambda: sel().log_tool_invocation(
                **{**row, "metadata": {**row["metadata"], "left_to_owner": code}},
                outcome="self_apply_declined",
            )
        )
    except Exception:  # noqa: BLE001 - the card is the owner's either way
        logger.warning("a Bot's own change left to its card was not recorded")


async def propose_and_apply(
    request: web.Request,
    slot_key: str,
    sk: str,
    *,
    member: str,
    request_name: str,
    kind: str,
    params: Any,
    reason: Any,
    unattended: bool,
) -> web.Response | None:
    """The card for *request_name*, applied when the owner lets *member* skip it.

    ``None`` when the request is not listed for this Bot or the policy turns self-apply
    off: the caller then proposes the card exactly as it always did.
    """
    if request_name not in SELF_APPLY_REQUESTS or not unattended:
        # A turn the owner sent (asking for a goal to approve, say) keeps its card:
        # the owner is there to press it. Only a turn nobody sent skips it.
        return None
    if kind == catalog.KIND_CREWMATE_GOAL and not (
        isinstance(params, dict) and params.get("goal_id")
    ):
        # Only new text for a goal the Bot already has: an added goal stays a card.
        # Undoing an addition deletes the goal, and the delete takes the goal off
        # every milestone linked to it since, links the Undo has no record of.
        return None
    cfg = await asyncio.to_thread(KiroCrewConfig.load)
    if not listed(cfg, member, request_name):
        return None
    if not await asyncio.to_thread(policy_allows_self_apply, sk, member):
        return None
    from kiro_crew.dashboard.handlers import change_cards as card_routes
    from kiro_crew.dashboard.handlers.change_cards_propose import propose_in_slot

    if kind == catalog.KIND_CREWMATE_GOAL and isinstance(params, dict):
        # The card's Heartbeat checkbox starts unticked: turning a Heartbeat on spends
        # credits and stays the owner's choice, so the card the gateway applies never
        # shows it ticked, and a card left to the owner lets them tick it.
        params = {**params, "heartbeat": False}
    try:
        public = await propose_in_slot(
            request.app["state"],
            slot_key,
            sk,
            kind=kind,
            params=params,
            reason=reason,
            app=request.app,
        )
    except (card_routes.CardError, catalog.CardCatalogError) as exc:
        return card_routes._refusal(exc)
    try:
        applied = await _apply(
            request,
            public,
            sk=sk,
            member=member,
            request_name=request_name,
            unattended=unattended,
        )
    except _CardUnsaved:
        return _deny(
            503,
            "card_not_returned",
            "The card is in the chat, but Kiro Crew could not hand it back to your owner. "
            "Nothing changed.",
        )
    if applied is None:
        # The card as it stands now: an owner who acted on it meanwhile (declined,
        # applied, edited) is what the Bot hears about, not the first proposal.
        from kiro_crew.dashboard import change_cards as cards

        try:
            store = cards.card_store_for(request.app["state"])
            now = store.public(store.get(public.get("id")))
        except cards.CardError:
            now = public
        return web.json_response({**now, "delivered_clients": public.get("delivered_clients", 0)})
    unrecorded = applied.pop("checkpoint_failed", False) is True
    if applied.get("status") == "undone":
        next_text = UNDONE_NEXT
    elif unrecorded:
        next_text = UNRECORDED_NEXT
    elif not (applied.get("plan") or {}).get("undo"):
        next_text = NO_UNDO_NEXT
    else:
        next_text = APPLIED_NEXT
    if (
        kind == catalog.KIND_CREWMATE_GOAL
        and applied.get("status") == "applied"
        and isinstance(params, dict)
        and await asyncio.to_thread(_heartbeat_unanswered, member)
    ):
        next_text += HEARTBEAT_ASK
    return web.json_response(
        {
            **applied,
            "delivered_clients": public.get("delivered_clients", 0),
            "self_applied": True,
            "next": next_text,
        }
    )
