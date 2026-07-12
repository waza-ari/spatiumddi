"""IPAM mirror lifecycle for DHCP static reservations (#618).

A reservation owns an ``ip_address`` row: ``status="static_dhcp"``, back-linked
via ``IPAddress.static_assignment_id``, so the subnet view shows the
reservation alongside regular addresses and a dynamic pool can't hand the
address out from under it.

These helpers used to live inside ``api/v1/dhcp/statics.py`` and were therefore
only reachable from the per-reservation CRUD handlers. The paths that destroy
reservations *wholesale* skipped them, because those paths delete through FK
CASCADE (or a Core ``DELETE``) and run no per-row Python. The result was an
``ip_address`` row stranded at ``status="static_dhcp"`` pointing at a
reservation Postgres had already removed: not allocated, not free, not
reclaimable by any sweeper.

They live here so those paths can reuse them without importing an HTTP router.
Wired in as of #618:

* scope permanent-delete (``ai.operations_risky._apply_delete_scope``)
* trash permanent-delete (``api.v1.admin.trash.permanent_delete_from_trash``)
* the nightly purge sweep (``tasks.trash_purge``)
* DHCP server-group delete (``ai.operations_risky._apply_delete_group``)
* DHCP-import ``overwrite`` (``services.dhcp_import.commit``)

KNOWN GAP — ``services.dhcp.pull_leases._upsert_scope`` still Core-DELETEs a
Windows scope's reservations and re-inserts them from the wire without going
through here, so a UI-created reservation's mirror is stranded on the next
Windows scope sync. It is deliberately NOT fixed with a plain detach: that
reconciler runs on a schedule, and a detach would tear down and recreate the
forward A record on every pass for reservations that never changed. It needs a
re-point-by-IP reconcile instead. Tracked separately.
"""

from __future__ import annotations

import ipaddress
import uuid

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dhcp import DHCPScope, DHCPStaticAssignment
from app.models.ipam import IPAddress, Subnet
from app.services.dhcp.ipam_mirror import insert_ipam_mirror_row

__all__ = [
    "assert_static_conflicts",
    "detach_ipam_for_scope_statics",
    "detach_ipam_for_static",
    "ensure_static_for_ipam",
    "remirror_scope_statics",
    "remove_ipam_for_scope_statics",
    "remove_ipam_for_static",
    "remove_static_for_ipam",
    "upsert_ipam_for_static",
]


async def assert_static_conflicts(
    db: AsyncSession,
    scope: DHCPScope,
    ip: str,
    mac: str,
    *,
    exclude_id: uuid.UUID | None = None,
) -> None:
    """Shared reservation conflict checks — raises ``HTTPException`` on conflict.

    Used by both the DHCP statics API (``api/v1/dhcp/statics.py``) and the IPAM
    auto-create path (``ensure_static_for_ipam``) so the two entry points enforce
    *identical* rules:

    1. The MAC must not already be reserved elsewhere in the same server group
       (409). Uniqueness is per-group across every scope the group serves.
    2. The IP must be a valid address (422) that falls inside the scope's subnet
       (422). Kea renders the reservation nested inside that subnet's ``subnet4``
       stanza and Windows keys reservations by the scope's network address, so an
       out-of-CIDR reservation ships structurally invalid config (#619).

    It deliberately does **not** reject an IP that falls inside a *dynamic pool*:
    in-pool reservations are the standard idiom on Kea / FortiGate / Windows and
    that check was dropped in #631.
    """
    # 1. MAC dup across every scope served by the same group.
    same_mac = await db.execute(
        select(DHCPStaticAssignment)
        .join(DHCPScope, DHCPStaticAssignment.scope_id == DHCPScope.id)
        .where(
            DHCPScope.group_id == scope.group_id,
            DHCPStaticAssignment.mac_address == mac,
        )
    )
    for row in same_mac.scalars().all():
        if exclude_id is not None and row.id == exclude_id:
            continue
        raise HTTPException(
            status_code=409,
            detail=f"MAC {mac} already reserved in this group in scope {row.scope_id}",
        )

    # 2. IP validity + subnet-CIDR containment.
    try:
        ip_addr = ipaddress.ip_address(ip)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Invalid IP: {e}") from e
    subnet_row = await db.get(Subnet, scope.subnet_id)
    if subnet_row is not None:
        try:
            network = ipaddress.ip_network(str(subnet_row.network), strict=False)
        except ValueError:  # pragma: no cover — a malformed subnet CIDR can't be validated against
            network = None
        if network is not None and ip_addr not in network:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"IP {ip} is outside the scope's subnet {network}. "
                    "A reservation must fall inside the subnet its scope serves."
                ),
            )


def _norm_mac(raw: str | None) -> str:
    """12 lowercase hex chars, delimiters stripped — for change-detection only."""
    if not raw:
        return ""
    return "".join(c for c in raw.lower() if c in "0123456789abcdef")


async def ensure_static_for_ipam(
    db: AsyncSession,
    subnet_id: uuid.UUID,
    ip_row: IPAddress,
    *,
    mac: str,
    hostname: str | None,
    user: object,
) -> list[DHCPStaticAssignment]:
    """Create/update the DHCP reservation(s) mirroring an IPAM ``static_dhcp`` row.

    The reverse of :func:`upsert_ipam_for_static`. The mirror historically only
    flowed reservation→IPAM, so an IPAM row marked ``status='static_dhcp'`` had no
    matching ``DHCPStaticAssignment`` — nothing told the DHCP server to stop
    leasing the IP (a real duplicate-IP risk once in-pool reservations were
    allowed, #631). This closes that gap: when an IPAM address becomes
    ``static_dhcp`` with a MAC, every DHCP scope serving its subnet gets a
    reservation.

    * **No scope serves the subnet** → no-op (returns ``[]``); a plain IPAM row is
      all we can represent.
    * **Multiple scopes** (a subnet served by more than one server group) → a
      reservation in each; per-group MAC uniqueness keeps that safe, and the IPAM
      mirror back-links to the first.
    * **Idempotent** — an existing reservation for this IP in a scope is *updated*
      (MAC / hostname) rather than duplicated, so it doubles as the MAC-change
      path on update.

    Raises ``HTTPException`` (via :func:`assert_static_conflicts`) if the MAC is
    already reserved elsewhere in the group or the IP leaves the subnet CIDR —
    surfaced to the IPAM caller so we never half-commit.
    """
    from app.api.v1.dhcp._audit import write_audit  # noqa: PLC0415 — avoid api→service cycle
    from app.core.agent_wake import collect_wake, dhcp_group_channel  # noqa: PLC0415
    from app.services.dhcp.windows_writethrough import push_static_change  # noqa: PLC0415

    scopes = (
        (await db.execute(select(DHCPScope).where(DHCPScope.subnet_id == subnet_id)))
        .scalars()
        .all()
    )
    ip_str = str(ip_row.address)
    host = hostname or ""
    touched: list[DHCPStaticAssignment] = []
    linked = False
    for scope in scopes:
        existing = (
            await db.execute(
                select(DHCPStaticAssignment).where(
                    DHCPStaticAssignment.scope_id == scope.id,
                    DHCPStaticAssignment.ip_address == ip_str,
                )
            )
        ).scalar_one_or_none()

        if existing is not None:
            changed = (
                _norm_mac(str(existing.mac_address)) != _norm_mac(mac) or existing.hostname != host
            )
            existing.ip_address_id = ip_row.id
            if changed:
                await assert_static_conflicts(db, scope, ip_str, mac, exclude_id=existing.id)
                prev_mac, prev_ip = str(existing.mac_address), str(existing.ip_address)
                existing.mac_address = mac
                existing.hostname = host
                await db.flush()
                await push_static_change(
                    db, existing, action="update", prev_mac=prev_mac, prev_ip=prev_ip
                )
                collect_wake(dhcp_group_channel(scope.group_id))
                write_audit(
                    db,
                    user=user,  # type: ignore[arg-type]
                    action="update",
                    resource_type="dhcp_static_assignment",
                    resource_id=str(existing.id),
                    resource_display=f"{mac}->{ip_str}",
                )
                touched.append(existing)
            if not linked:
                ip_row.static_assignment_id = str(existing.id)
                linked = True
            continue

        # No reservation yet on this scope — create one.
        await assert_static_conflicts(db, scope, ip_str, mac)
        st = DHCPStaticAssignment(
            scope_id=scope.id,
            ip_address=ip_str,
            mac_address=mac,
            hostname=host,
            created_by_user_id=getattr(user, "id", None),
            ip_address_id=ip_row.id,
        )
        db.add(st)
        await db.flush()
        await push_static_change(db, st, action="create")
        collect_wake(dhcp_group_channel(scope.group_id))
        if not linked:
            ip_row.static_assignment_id = str(st.id)
            linked = True
        write_audit(
            db,
            user=user,  # type: ignore[arg-type]
            action="create",
            resource_type="dhcp_static_assignment",
            resource_id=str(st.id),
            resource_display=f"{mac}->{ip_str}",
            new_value={
                "ip_address": ip_str,
                "mac_address": mac,
                "hostname": host,
                "auto_created_from": "ipam",
            },
        )
        touched.append(st)
    return touched


async def remove_static_for_ipam(db: AsyncSession, ip_row: IPAddress, *, user: object) -> int:
    """Delete the reservation(s) mirroring an IPAM row that just left ``static_dhcp``.

    The reverse-teardown counterpart to :func:`ensure_static_for_ipam`, used when
    ``update_address`` transitions a row *away* from ``status='static_dhcp'`` (the
    ``delete_address`` path already sweeps ``ip_address_id``-linked reservations
    through the same write-through). Reuses the batched write-through so Windows /
    FortiGate members drop the reservation before we commit. Returns the count.
    """
    from app.api.v1.dhcp._audit import write_audit  # noqa: PLC0415
    from app.core.agent_wake import collect_wake, dhcp_group_channel  # noqa: PLC0415
    from app.services.dhcp.windows_writethrough import push_statics_bulk_delete  # noqa: PLC0415

    rows = list(
        (
            await db.execute(
                select(DHCPStaticAssignment).where(DHCPStaticAssignment.ip_address_id == ip_row.id)
            )
        )
        .scalars()
        .all()
    )
    if not rows:
        return 0
    await push_statics_bulk_delete(db, rows)
    woken: set[uuid.UUID] = set()
    for st in rows:
        scope = await db.get(DHCPScope, st.scope_id)
        if scope is not None and scope.group_id not in woken:
            collect_wake(dhcp_group_channel(scope.group_id))
            woken.add(scope.group_id)
        write_audit(
            db,
            user=user,  # type: ignore[arg-type]
            action="delete",
            resource_type="dhcp_static_assignment",
            resource_id=str(st.id),
            resource_display=f"{st.mac_address}->{st.ip_address}",
        )
        await db.delete(st)
    ip_row.static_assignment_id = None
    return len(rows)


async def upsert_ipam_for_static(
    db: AsyncSession,
    scope: DHCPScope,
    st: DHCPStaticAssignment,
    *,
    action: str = "create",
) -> None:
    """Create or update the IPAM row mirroring a static DHCP assignment.

    The static is the source of truth for hostname/MAC; IPAM reflects it with
    ``status='static_dhcp'`` and a back-link via ``static_assignment_id`` so the
    subnet view shows the reservation alongside regular addresses.
    """
    ip_str = str(st.ip_address)
    # Detach any previous IPAM row that was pointing at this static (IP change).
    prior = await db.execute(select(IPAddress).where(IPAddress.static_assignment_id == str(st.id)))
    for row in prior.scalars().all():
        if str(row.address) == ip_str:
            continue
        row.static_assignment_id = None
        if row.status == "static_dhcp":
            row.status = "allocated"
    # Find or create the IPAM row for this IP within the scope's subnet.
    res = await db.execute(
        select(IPAddress).where(IPAddress.subnet_id == scope.subnet_id, IPAddress.address == ip_str)
    )
    row = res.scalar_one_or_none()
    if row is None:
        # #564 — a concurrent Kea agent lease-event / Sync-DHCP writer
        # may have already mirrored a dynamic lease at this IP. Insert
        # inside a savepoint so the unique-violation self-heals into the
        # incumbent row (which we then overwrite to static_dhcp — the
        # static is the source of truth) instead of 500-ing on
        # uq_ip_address_subnet_address.
        candidate = IPAddress(subnet_id=scope.subnet_id, address=ip_str, status="static_dhcp")
        row, _created = await insert_ipam_mirror_row(db, candidate)
    row.hostname = st.hostname or row.hostname
    row.mac_address = str(st.mac_address)
    row.status = "static_dhcp"
    row.static_assignment_id = str(st.id)
    await db.flush()
    st.ip_address_id = row.id
    # Fire DNS sync so forward/reverse records follow the static.
    from app.api.v1.ipam.router import _sync_dns_record  # noqa: PLC0415

    subnet_row = await db.get(Subnet, scope.subnet_id)
    if subnet_row is not None and row.hostname:
        try:
            await _sync_dns_record(db, row, subnet_row, action=action)
        except Exception:  # noqa: BLE001 — DNS sync is best-effort
            pass


async def detach_ipam_for_static(
    db: AsyncSession,
    st: DHCPStaticAssignment,
    *,
    to_status: str = "available",
) -> None:
    """Release the IPAM row back to ``available`` when the static is removed.

    Also tears down the forward A (DNS sync with action=delete).

    The row is freed to ``available`` (not ``allocated``): the IP no longer
    holds a reservation, and — crucially — a leftover ``allocated`` /
    ``auto_from_lease=False`` row is skipped by the agent's lease-mirror refresh
    (it only re-mirrors ``available`` or ``auto_from_lease`` rows), so it would
    shadow a future dynamic lease at that IP AND never be reaped. ``available``
    lets a new lease reclaim the row (#478).

    ``to_status="reserved"`` is the opt-in "hold the address in IPAM after the
    DHCP config is gone" variant — the caller must be an explicitly destructive
    path that asked for it.
    """
    from app.api.v1.ipam.router import _sync_dns_record  # noqa: PLC0415

    res = await db.execute(select(IPAddress).where(IPAddress.static_assignment_id == str(st.id)))
    for row in res.scalars().all():
        subnet_row = await db.get(Subnet, row.subnet_id)
        if subnet_row is not None:
            try:
                await _sync_dns_record(db, row, subnet_row, action="delete")
            except Exception:  # noqa: BLE001 — DNS sync is best-effort
                pass
        row.static_assignment_id = None
        if row.status == "static_dhcp":
            row.status = to_status


async def detach_ipam_for_scope_statics(
    db: AsyncSession,
    scope_id: uuid.UUID,
    *,
    to_status: str = "available",
) -> int:
    """Detach the IPAM mirror of every reservation under ``scope_id``.

    Called by the paths that are about to destroy the reservations physically
    (scope permanent-delete, trash permanent-delete, purge sweep) — the FK
    CASCADE that removes them runs no Python, so the mirror has to be released
    here, *before* the delete, while the rows are still readable.

    ``include_deleted`` because by this point the reservations are themselves
    soft-deleted (stamped as part of their scope's batch), so the global filter
    would otherwise hide the very rows we need to clean up.

    Returns the number of reservations processed.
    """
    res = await db.execute(
        select(DHCPStaticAssignment)
        .where(DHCPStaticAssignment.scope_id == scope_id)
        .execution_options(include_deleted=True)
    )
    statics = list(res.scalars().all())
    for st in statics:
        await detach_ipam_for_static(db, st, to_status=to_status)
    return len(statics)


async def remove_ipam_for_static(db: AsyncSession, st: DHCPStaticAssignment) -> int:
    """DELETE the IPAM mirror row(s) for a reservation (not just free them).

    ``detach_ipam_for_static`` sets ``status="available"`` and keeps the row.
    But a persisted ``available`` row still renders as an explicit line in the
    IPAM subnet table (the frontend paints one row per address; "free" is the
    *absence* of a row), so a former reservation kept lingering visibly after
    its scope was deleted — and kept counting toward the subnet's utilization.
    This deletes the ``ip_address`` mirror so the IP folds back into a
    "N free · click to allocate" gap and drops out of the allocated count.

    Tears down the forward/reverse DNS first (same as the detach path). Used by
    the wholesale reservation-removal paths (scope / group / import / purge).
    Returns the number of rows removed.
    """
    from app.api.v1.ipam.router import _sync_dns_record  # noqa: PLC0415

    res = await db.execute(select(IPAddress).where(IPAddress.static_assignment_id == str(st.id)))
    removed = 0
    for row in res.scalars().all():
        subnet_row = await db.get(Subnet, row.subnet_id)
        if subnet_row is not None:
            try:
                await _sync_dns_record(db, row, subnet_row, action="delete")
            except Exception:  # noqa: BLE001 — DNS sync is best-effort
                pass
        # Clear the forward FK before the delete so the ORM's in-memory
        # ``st`` doesn't hang onto a stale id (the DB FK is ON DELETE SET NULL).
        if st.ip_address_id == row.id:
            st.ip_address_id = None
        await db.delete(row)
        removed += 1
    return removed


async def remove_ipam_for_scope_statics(db: AsyncSession, scope_id: uuid.UUID) -> int:
    """DELETE the IPAM mirror of every reservation under ``scope_id``.

    The delete-the-row counterpart to ``detach_ipam_for_scope_statics`` (see
    ``remove_ipam_for_static`` for why deleting, not freeing, is required). Uses
    ``include_deleted`` because the reservations may already be soft-deleted as
    part of their scope's batch by the time this runs. Returns the number of
    mirror rows removed.
    """
    res = await db.execute(
        select(DHCPStaticAssignment)
        .where(DHCPStaticAssignment.scope_id == scope_id)
        .execution_options(include_deleted=True)
    )
    removed = 0
    for st in res.scalars().all():
        removed += await remove_ipam_for_static(db, st)
    return removed


async def remirror_scope_statics(db: AsyncSession, scope: DHCPScope) -> int:
    """Re-create the IPAM mirror for each of a restored scope's reservations.

    Counterpart to ``remove_ipam_for_scope_statics``: soft-deleting a scope now
    deletes its ``static_dhcp`` mirror rows, so a Trash restore has to put them
    back. ``upsert_ipam_for_static`` re-creates the row (status + back-link) and
    re-syncs DNS; its #564 savepoint self-heal reclaims the IP if it was taken
    during the Trash window (the static is the source of truth). Call AFTER the
    batch has been un-stamped so the statics are visible. Returns the count.
    """
    res = await db.execute(
        select(DHCPStaticAssignment).where(DHCPStaticAssignment.scope_id == scope.id)
    )
    statics = list(res.scalars().all())
    for st in statics:
        await upsert_ipam_for_static(db, scope, st, action="create")
    return len(statics)
