"""DHCP static assignment CRUD + conflict detection."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, SuperAdmin
from app.api.v1.dhcp._audit import write_audit
from app.core.agent_wake import collect_wake, dhcp_group_channel
from app.core.dns_names import validate_hostname
from app.core.permissions import require_resource_permission
from app.models.dhcp import DHCPScope, DHCPStaticAssignment
from app.services.dhcp.static_ipam import (
    assert_static_conflicts,
    detach_ipam_for_static,
    upsert_ipam_for_static,
)
from app.services.dhcp.windows_writethrough import push_static_change
from app.services.tags import apply_tag_filter

router = APIRouter(
    tags=["dhcp"], dependencies=[Depends(require_resource_permission("dhcp_static"))]
)


def _validate_optional_hostname(v: str | None) -> str | None:
    """Reservation hostname is optional; validate the RFC 1123 form when set.

    Operator-entered (not client-supplied), so a malformed value is rejected
    rather than sanitized (issue #597). ``""`` / ``None`` pass through.
    """
    if v is None or v.strip() == "":
        return v
    return validate_hostname(v)


def _no_scope_move(v: uuid.UUID | None) -> uuid.UUID | None:
    """Reject a body-supplied ``scope_id`` on reservation create/update (#619).

    A reservation belongs to its scope — uniqueness is keyed on it and Kea renders
    the reservation nested inside that scope's ``subnet4`` stanza, so there is no
    renderable form of a relocated row. On create the scope comes from the path;
    on update it cannot change at all. Either way, a value here means the caller
    expects something we will not do, so say so instead of silently ignoring it.
    """
    if v is not None:
        raise ValueError(
            "scope_id cannot be set from the request body. A reservation belongs to "
            "its scope; to move one, delete it and re-create it under the target scope."
        )
    return v


class StaticCreate(BaseModel):
    ip_address: str
    mac_address: str
    hostname: str = ""
    description: str = ""
    client_id: str | None = None
    # DHCPv6 DUID (issue #368) — on a v6 scope the reservation is keyed on
    # this instead of the MAC. The MAC stays required at the model level.
    duid: str | None = None
    options_override: dict[str, Any] | None = None
    ip_address_id: uuid.UUID | None = None
    tags: dict[str, Any] = Field(default_factory=dict)

    # Declared only so a body ``scope_id`` is REJECTED rather than silently
    # dropped (#619) — it is a path parameter here, and Pydantic's default
    # ``extra="ignore"`` would swallow it with a 200 and no effect. Blanket
    # ``extra="forbid"`` would do that too, but it would also 422 the common
    # GET → edit → PUT round-trip (StaticResponse carries ``id`` /
    # ``created_at`` / ``modified_at``), so reject the one field that means
    # something and keep ignoring the server-owned ones.
    scope_id: uuid.UUID | None = None

    _reject_scope_id = field_validator("scope_id")(_no_scope_move)

    @field_validator("hostname")
    @classmethod
    def _hostname(cls, v: str) -> str:
        return _validate_optional_hostname(v) or ""


class StaticUpdate(BaseModel):
    ip_address: str | None = None
    mac_address: str | None = None
    hostname: str | None = None
    description: str | None = None
    client_id: str | None = None
    duid: str | None = None
    options_override: dict[str, Any] | None = None
    ip_address_id: uuid.UUID | None = None
    tags: dict[str, Any] | None = None

    # A reservation cannot be re-pointed at another scope: the scope is part of
    # its identity (uniqueness is keyed on it, and Kea renders the reservation
    # nested inside the scope's ``subnet4`` stanza), so there is no renderable
    # form of a relocated row. Declared here purely to REJECT it — sending one
    # used to be a silent 200-no-op (#619). See the note on StaticCreate for why
    # this is a field validator and not ``extra="forbid"``.
    scope_id: uuid.UUID | None = None

    _reject_scope_id = field_validator("scope_id")(_no_scope_move)

    @field_validator("hostname")
    @classmethod
    def _hostname(cls, v: str | None) -> str | None:
        return _validate_optional_hostname(v)


class StaticResponse(BaseModel):
    id: uuid.UUID
    scope_id: uuid.UUID
    ip_address: str
    mac_address: str
    hostname: str
    description: str
    client_id: str | None
    duid: str | None = None
    options_override: dict[str, Any] | None
    ip_address_id: uuid.UUID | None
    tags: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    modified_at: datetime

    model_config = {"from_attributes": True}

    @field_validator("ip_address", "mac_address", mode="before")
    @classmethod
    def _inet_mac_to_str(cls, v: Any) -> Any:
        return str(v) if v is not None else v


async def _conflict_check(
    db, scope: DHCPScope, ip: str, mac: str, exclude_id: uuid.UUID | None = None
) -> None:
    """Reject a reservation that dups a MAC in the group or leaves the subnet CIDR.

    Delegates to the shared :func:`assert_static_conflicts` so this HTTP path and
    the IPAM auto-create path enforce identical rules. In-pool reservations are
    *allowed* — that former 409 was dropped in #631 (Kea / FortiGate / Windows all
    honor a reservation inside a dynamic range, and it's the standard idiom).
    """
    await assert_static_conflicts(db, scope, ip, mac, exclude_id=exclude_id)


@router.get("/scopes/{scope_id}/statics", response_model=list[StaticResponse])
async def list_statics(
    scope_id: uuid.UUID,
    db: DB,
    _: CurrentUser,
    tag: list[str] = Query(default_factory=list),
) -> list[DHCPStaticAssignment]:
    stmt = select(DHCPStaticAssignment).where(DHCPStaticAssignment.scope_id == scope_id)
    stmt = apply_tag_filter(stmt, DHCPStaticAssignment.tags, tag)
    res = await db.execute(stmt)
    return list(res.scalars().all())


@router.post(
    "/scopes/{scope_id}/statics",
    response_model=StaticResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_static(
    scope_id: uuid.UUID, body: StaticCreate, db: DB, user: SuperAdmin
) -> DHCPStaticAssignment:
    scope = await db.get(DHCPScope, scope_id)
    if scope is None:
        raise HTTPException(status_code=404, detail="Scope not found")
    await _conflict_check(db, scope, body.ip_address, body.mac_address)
    st = DHCPStaticAssignment(
        scope_id=scope_id,
        created_by_user_id=user.id,
        **body.model_dump(exclude={"scope_id"}),
    )
    db.add(st)
    await db.flush()
    await push_static_change(db, st, action="create")
    collect_wake(dhcp_group_channel(scope.group_id))
    await upsert_ipam_for_static(db, scope, st)
    write_audit(
        db,
        user=user,
        action="create",
        resource_type="dhcp_static_assignment",
        resource_id=str(st.id),
        resource_display=f"{body.mac_address}->{body.ip_address}",
        new_value=body.model_dump(mode="json"),
    )
    await db.commit()
    await db.refresh(st)
    return st


@router.put("/statics/{static_id}", response_model=StaticResponse)
async def update_static(
    static_id: uuid.UUID, body: StaticUpdate, db: DB, user: SuperAdmin
) -> DHCPStaticAssignment:
    st = await db.get(DHCPStaticAssignment, static_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Static assignment not found")
    scope = await db.get(DHCPScope, st.scope_id)
    if scope is None:
        raise HTTPException(status_code=404, detail="Scope not found")
    # Capture the old MAC + IP before mutating so the write-through can
    # remove-then-add on Windows if either changed (#426 — Windows can't
    # relocate a reservation's IP via Set-).
    prev_mac = str(st.mac_address)
    prev_ip = str(st.ip_address)
    changes = body.model_dump(exclude_none=True)
    new_ip = changes.get("ip_address", str(st.ip_address))
    new_mac = changes.get("mac_address", str(st.mac_address))
    if "ip_address" in changes or "mac_address" in changes:
        await _conflict_check(db, scope, new_ip, new_mac, exclude_id=st.id)
    for k, v in changes.items():
        setattr(st, k, v)
    await db.flush()
    await push_static_change(db, st, action="update", prev_mac=prev_mac, prev_ip=prev_ip)
    collect_wake(dhcp_group_channel(scope.group_id))
    await upsert_ipam_for_static(db, scope, st, action="update")
    write_audit(
        db,
        user=user,
        action="update",
        resource_type="dhcp_static_assignment",
        resource_id=str(st.id),
        resource_display=f"{st.mac_address}->{st.ip_address}",
        changed_fields=list(changes.keys()),
        new_value=body.model_dump(mode="json", exclude_none=True),
    )
    await db.commit()
    await db.refresh(st)
    return st


@router.delete("/statics/{static_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_static(static_id: uuid.UUID, db: DB, user: SuperAdmin) -> None:
    st = await db.get(DHCPStaticAssignment, static_id)
    if st is None:
        raise HTTPException(status_code=404, detail="Static assignment not found")
    scope = await db.get(DHCPScope, st.scope_id)
    if scope is not None:
        collect_wake(dhcp_group_channel(scope.group_id))
    await push_static_change(db, st, action="delete")
    await detach_ipam_for_static(db, st)
    write_audit(
        db,
        user=user,
        action="delete",
        resource_type="dhcp_static_assignment",
        resource_id=str(st.id),
        resource_display=f"{st.mac_address}->{st.ip_address}",
    )
    await db.delete(st)
    await db.commit()
