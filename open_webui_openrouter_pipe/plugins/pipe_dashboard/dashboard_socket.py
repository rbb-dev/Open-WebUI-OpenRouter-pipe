from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from typing import Any

from ...core.warn_latch import warn_level
from .authz import (
    _VIEW_MODEL_UNREAD,
    can_view,
    can_view_known,
    remember_socket_user_id,
    resolve_socket_user_id,
    resolve_user,
    resolve_view_model,
)

logger = logging.getLogger(__name__)

VIEWERS_ROOM_PREFIX = "pipe_dashboard_viewers"
DASHBOARD_EVENT = "openrouter:pipe_dashboard"
SUB_EVENT = "openrouter:pipe_dashboard:sub"
DENIED_EVENT = "openrouter:pipe_dashboard:denied"
CONFIG_EVENT = "openrouter:pipe_dashboard:config"


def viewers_room(pipe_id: str) -> str:
    return f"{VIEWERS_ROOM_PREFIX}:{pipe_id}"

_config_change_n = 0


def new_config_change() -> str:
    global _config_change_n
    _config_change_n += 1
    return f"{os.getpid()}-{_config_change_n}"


_registered = False
_resync = False
_pipe_getters: dict[str, Any] = {}

_warned_import_sites: set[str] = set()

_warned_undetermined: set[str] = set()


async def _socket_dashboard_state(pipe: Any) -> tuple[bool, bool]:
    from .config_service import stored_gate_valves

    merged, read_ok = await stored_gate_valves(
        getattr(pipe, "id", ""), getattr(pipe, "valves", None)
    )
    if not read_ok:
        _level = warn_level(_warned_undetermined, "socket_gate")
        logger.log(
            _level,
            "pipe_dashboard: the stored valve row could not be read, so the dashboard's "
            "own state is undetermined this tick; nobody is evicted and the tick is "
            "decided again on the next one",
        )
        return False, False
    if not bool(merged.get("ENABLE_PLUGIN_SYSTEM", False)):
        return False, True
    return bool(merged.get("PIPE_DASHBOARD_ENABLE", True)), True


async def _socket_dashboard_enabled(pipe: Any) -> bool:
    return (await _socket_dashboard_state(pipe))[0]


def _current_pipe(pipe_id: str) -> Any:
    getter = _pipe_getters.get(pipe_id)
    return getter() if getter else None


async def _evict(sio: Any, sid: str, reason: str, pipe_id: str) -> None:
    from .cluster import forget_viewer

    logger.warning("pipe_dashboard: evicting viewer sid=%s (%s)", sid, reason)
    await forget_viewer(pipe_id, sid)
    try:
        await sio.leave_room(sid, viewers_room(pipe_id))
        await sio.emit(DENIED_EVENT, {}, room=sid)
    except Exception:
        logger.warning("pipe_dashboard viewer eviction failed for sid=%s", sid, exc_info=True)


async def _deny(sio: Any, sid: str, pipe_id: str) -> None:
    from .cluster import forget_viewer

    await forget_viewer(pipe_id, sid)
    try:
        await sio.leave_room(sid, viewers_room(pipe_id))
    except Exception:
        logger.debug("pipe_dashboard leave_room failed for sid=%s", sid, exc_info=True)
    try:
        await sio.emit(DENIED_EVENT, {}, room=sid)
    except Exception:
        logger.debug("pipe_dashboard denied-notice emit failed for sid=%s", sid, exc_info=True)


async def _evict_every_viewer(pipe_id: str) -> None:
    try:
        from open_webui.socket.main import get_session_ids_from_room, sio
    except Exception:  # noqa: BLE001
        return
    for sid in list(get_session_ids_from_room(viewers_room(pipe_id)) or []):
        await _evict(sio, sid, "dashboard disabled", pipe_id)


async def _pipe_dashboard_sub(sid: str, data: Any = None) -> None:
    await admit_viewer(sid, str((data or {}).get("pipe") or ""))


async def admit_viewer(sid: str, pipe_id: str, user_id: str | None = None) -> bool:
    global _resync
    from .cluster import ensure_dashboard_pipe, record_viewer

    pipe = await ensure_dashboard_pipe(pipe_id) if pipe_id else None
    if not pipe_id or pipe is None:
        logger.warning(
            "pipe_dashboard: viewer sid=%s refused (no registered install %r)",
            sid,
            pipe_id,
        )
        try:
            from open_webui.socket.main import sio

            await _deny(sio, sid, pipe_id)
        except Exception:
            logger.debug("pipe_dashboard unknown-install notice failed for sid=%s", sid, exc_info=True)
        return False
    enabled, read_ok = await _socket_dashboard_state(pipe)
    if not enabled:
        logger.warning(
            "pipe_dashboard: viewer sid=%s refused (dashboard %s)",
            sid,
            "switched off" if read_ok else "state undetermined: the stored valve row "
            "could not be read",
        )
        try:
            from open_webui.socket.main import sio

            await _deny(sio, sid, pipe_id)
        except Exception:
            logger.debug("pipe_dashboard disabled-notice emit failed for sid=%s", sid, exc_info=True)
        return False
    uid = user_id or await resolve_socket_user_id(sid)
    user = await resolve_user(uid)
    if not await can_view(user, pipe):
        try:
            from open_webui.socket.main import sio

            await _deny(sio, sid, pipe_id)
        except Exception:
            logger.debug("pipe_dashboard denied-notice emit failed for sid=%s", sid, exc_info=True)
        return False
    try:
        from open_webui.socket.main import sio

        await sio.enter_room(sid, viewers_room(pipe_id))
    except Exception:
        logger.debug("pipe_dashboard sub failed for sid=%s", sid, exc_info=True)
        return False
    if uid:
        if _socket_is_here(sio, sid):
            await remember_socket_user_id(sid, uid)
        await record_viewer(pipe_id, sid, uid)
    _resync = True
    return True


def _socket_is_here(sio: Any, sid: str) -> bool:
    try:
        return bool(sio.manager.is_connected(sid, "/"))
    except Exception:
        logger.debug("pipe_dashboard: could not tell whether socket %s is on this worker", sid, exc_info=True)
        return False


async def emit_config_changed(rev: Any, pipe_id: str, change: str | None = None) -> bool:
    try:
        from open_webui.socket.main import sio
    except ImportError:
        return False
    except Exception:
        logging.getLogger(__name__).warning(
            "open_webui.socket.main failed to import for a reason other than absence; "
            "the features that depend on it are now disabled",
            exc_info=True,
        )
        return False
    if change is None:
        change = new_config_change()
    try:
        await sio.emit(
            CONFIG_EVENT, {"rev": rev, "change": change}, room=viewers_room(pipe_id)
        )
        return True
    except Exception:
        logger.debug("pipe_dashboard config emit failed", exc_info=True)
        return False


def config_state_digest(valves: Any) -> str | None:
    if not isinstance(valves, str) or not valves:
        return None
    return hashlib.sha256(valves.encode("utf-8", "replace")).hexdigest()[:16]


async def read_config_rev(pipe_id: str) -> tuple[Any, str | None]:
    try:
        from open_webui.internal.db import get_async_db_context
        from open_webui.models.functions import Function
        from sqlalchemy import select

        async with get_async_db_context() as db:
            result = await db.execute(
                select(Function.updated_at, Function.valves).filter_by(id=pipe_id)
            )
            row = result.one_or_none()
    except Exception:
        logger.debug("pipe_dashboard config rev read failed", exc_info=True)
        return None, None
    if row is None:
        logger.debug("pipe_dashboard config rev unavailable for %s", pipe_id)
        return None, None
    rev, valves = row
    return rev, config_state_digest(valves)


async def _emit_config_rev(pipe_id: str, change: str | None = None) -> None:
    rev, _state = await read_config_rev(pipe_id)
    await emit_config_changed(rev, pipe_id, change)


_pending_emits: set[Any] = set()


class _ValveEventSink:
    async def handle_event(self, app: Any, event: Any, request: Any = None) -> None:
        name = getattr(event, "event", None)
        subject = getattr(event, "subject", None)
        if not isinstance(subject, dict) or not subject.get("id"):
            return
        pipe_id = str(subject["id"])
        pipe = _current_pipe(pipe_id)
        if pipe is None:
            return
        if name == "function.deleted":
            from .plugin import release_registrations_for

            release_registrations_for(pipe)
            pipe.close_when_idle()
            return
        if name != "function.valves_updated":
            return
        enabled, read_ok = await _socket_dashboard_state(pipe)
        if not enabled and read_ok:
            await _evict_every_viewer(pipe_id)
        change = (getattr(event, "data", None) or {}).get("pipe_config_change")
        try:
            task = asyncio.create_task(_emit_config_rev(pipe_id, change))
            _pending_emits.add(task)
            task.add_done_callback(_pending_emits.discard)
        except RuntimeError:
            logger.debug("pipe_dashboard valve event: no running loop")


_valve_sink = _ValveEventSink()


def register_valve_event_sink() -> bool:
    try:
        from open_webui.events import EVENT_SINKS
    except Exception:
        _level = warn_level(_warned_import_sites, 'events')
        logger.log(
            _level,
            "pipe_dashboard: valve event sink unavailable; instant config push disabled",
            exc_info=True,
        )
        return False
    try:
        EVENT_SINKS[:] = [s for s in EVENT_SINKS if type(s).__name__ != "_ValveEventSink"]
        EVENT_SINKS.append(_valve_sink)
        return True
    except Exception:
        logger.debug("pipe_dashboard valve sink registration failed", exc_info=True)
        return False


async def _publish_function_event(
    name: str, pipe_id: str, actor: Any, request: Any, data: dict[str, Any] | None
) -> bool:
    try:
        from open_webui.events import EVENTS, publish_event
    except Exception:
        _level = warn_level(_warned_import_sites, 'events')
        logger.log(
            _level,
            "pipe_dashboard: Open WebUI events unavailable; dashboard writes are not "
            "announced to event functions or webhooks",
            exc_info=True,
        )
        return False
    if request is None:
        from .http_routes import internal_request

        request = internal_request()
        if request is None:
            logger.debug("pipe_dashboard: no Open WebUI app to announce %s to", name)
            return False
    try:
        await publish_event(
            request, getattr(EVENTS, name), actor=actor, subject_id=pipe_id, data=data
        )
        return True
    except Exception:
        logger.log(
            warn_level(_warned_import_sites, f"publish:{name}"),
            "pipe_dashboard: Open WebUI did not take the %s event, so event functions and "
            "webhooks were not told about this write",
            name,
            exc_info=True,
        )
        return False


async def publish_valves_changed(
    pipe_id: str, actor: Any, request: Any = None, data: dict | None = None
) -> bool:
    return await _publish_function_event(
        "FUNCTION_VALVES_UPDATED", pipe_id, actor, request, data
    )


async def publish_function_updated(
    pipe_id: str, actor: Any, request: Any = None, data: dict[str, Any] | None = None
) -> bool:
    return await _publish_function_event("FUNCTION_UPDATED", pipe_id, actor, request, data)


def clear_socket_pipe_getter(instance: Any, name: str, pipe_id: str) -> None:
    current = _pipe_getters.get(pipe_id)
    if current is None or current == getattr(instance, name, None):
        _pipe_getters.pop(pipe_id, None)


def register_socket_handler(pipe_id: str = "", get_pipe: Any = None) -> bool:
    global _registered
    if get_pipe is not None and pipe_id:
        _pipe_getters[pipe_id] = get_pipe
    register_valve_event_sink()
    if _registered:
        return True
    try:
        from open_webui.socket.main import sio
    except Exception:
        _level = warn_level(_warned_import_sites, 'register')
        logger.log(
            _level,
            "pipe_dashboard: OWUI socket unavailable; the live dashboard cannot start",
            exc_info=True,
        )
        return False
    try:
        sio.on(SUB_EVENT, _pipe_dashboard_sub)
    except Exception:
        logger.debug("pipe_dashboard socket handler registration failed", exc_info=True)
        return False
    _registered = True
    return True


def consume_resync() -> bool:
    global _resync
    if _resync:
        _resync = False
        return True
    return False


def local_viewer_sids(pipe_id: str) -> list[str]:
    try:
        from open_webui.socket.main import get_session_ids_from_room
    except Exception:
        _level = warn_level(_warned_import_sites, 'viewer_sids')
        logger.log(
            _level,
            "pipe_dashboard: viewer lookup unavailable; no dashboard payloads will be emitted",
            exc_info=True,
        )
        return []
    try:
        return list(get_session_ids_from_room(viewers_room(pipe_id)) or [])
    except Exception:
        logger.debug("pipe_dashboard viewer lookup failed", exc_info=True)
        return []


async def emit_dashboard(
    payload: dict[str, Any], pipe_id: str, enabled: bool | None = None, *, everywhere: bool = False
) -> bool:
    if enabled is None:
        enabled = await _socket_dashboard_enabled(_current_pipe(pipe_id))
    if not enabled:
        return False
    try:
        from open_webui.socket.main import sio
    except Exception:
        _level = warn_level(_warned_import_sites, 'emit')
        logger.log(
            _level,
            "pipe_dashboard: OWUI socket unavailable; dashboard payloads are being dropped",
            exc_info=True,
        )
        return False
    try:
        await sio.emit(
            DASHBOARD_EVENT, payload, room=viewers_room(pipe_id), ignore_queue=not everywhere
        )
        return True
    except Exception:
        logger.debug("pipe_dashboard emit failed", exc_info=True)
        return False


async def reauthorize_shared_viewers(pipe_id: str, viewers: dict[str, str]) -> bool | None:
    from .cluster import forget_viewer

    pipe = _current_pipe(pipe_id)
    try:
        from open_webui.socket.main import get_user_id_from_session_pool, sio
    except Exception:
        _level = warn_level(_warned_import_sites, 'reauth')
        logger.log(
            _level,
            "pipe_dashboard: OWUI socket unavailable; viewer revocation checks are disabled",
            exc_info=True,
        )
        return None
    enabled, read_ok = await _socket_dashboard_state(pipe)
    if not enabled:
        if read_ok:
            for sid in viewers:
                await _evict(sio, sid, "dashboard disabled", pipe_id)
        return False
    resolved, model = await resolve_view_model(pipe)
    verdicts: dict[str, bool | None] = {}
    for sid, uid in viewers.items():
        if await get_user_id_from_session_pool(sid) != uid:
            await forget_viewer(pipe_id, sid)
            continue
        if uid not in verdicts:
            verdicts[uid] = await can_view_known(
                await resolve_user(uid), pipe, model if resolved else _VIEW_MODEL_UNREAD
            )
        if verdicts[uid] is False:
            await _evict(sio, sid, "authorization no longer holds", pipe_id)
    return enabled


async def reauthorize_local_viewers(pipe_id: str) -> bool | None:
    pipe = _current_pipe(pipe_id)
    try:
        from open_webui.socket.main import get_session_ids_from_room, sio
    except Exception:
        _level = warn_level(_warned_import_sites, 'reauth')
        logger.log(
            _level,
            "pipe_dashboard: OWUI socket unavailable; viewer revocation checks are disabled",
            exc_info=True,
        )
        return None
    enabled, read_ok = await _socket_dashboard_state(pipe)
    if not enabled:
        if read_ok:
            for sid in list(get_session_ids_from_room(viewers_room(pipe_id)) or []):
                await _evict(sio, sid, "dashboard disabled", pipe_id)
        return False
    sids = list(get_session_ids_from_room(viewers_room(pipe_id)) or [])
    if not sids:
        return enabled
    resolved, model = await resolve_view_model(pipe)
    verdicts: dict[str | None, bool | None] = {}
    for sid in sids:
        uid = await resolve_socket_user_id(sid)
        if uid not in verdicts:
            verdicts[uid] = await can_view_known(
                await resolve_user(uid), pipe, model if resolved else _VIEW_MODEL_UNREAD
            )
        if verdicts[uid] is False:
            await _evict(sio, sid, "authorization no longer holds", pipe_id)
    return enabled


register_socket_handler()
