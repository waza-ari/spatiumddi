"""In-pool DHCP static reservations (#631).

The old rule refused a static reservation whose IP fell inside a dynamic pool
(409 on the DHCP statics API, hard 422 on IPAM allocation). It was an
unexamined initial-implementation assumption with no test behind it — Kea /
FortiGate / Windows all honor an in-pool reservation, and it's the standard
idiom. These tests lock in the new behavior:

* the DHCP statics API accepts an in-pool reservation (was 409);
* IPAM allocation inside a pool is a *soft, overridable* warning (was 422);
* an IPAM ``status=static_dhcp`` row auto-creates the matching
  ``DHCPStaticAssignment`` on every scope serving the subnet, and drops it again
  when the row leaves ``static_dhcp`` / is deleted;
* pool-occupancy counts an in-pool reservation even when the device is offline.
"""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import create_access_token, hash_password
from app.models.auth import User
from app.models.dhcp import (
    DHCPLease,
    DHCPPool,
    DHCPScope,
    DHCPServer,
    DHCPServerGroup,
    DHCPStaticAssignment,
)
from app.models.ipam import IPAddress, IPBlock, IPSpace, Subnet
from app.services.dhcp.pool_occupancy import (
    compute_pool_occupancy,
    compute_pool_occupancy_batch,
)

CIDR = "10.70.0.0/24"
POOL_START = "10.70.0.100"
POOL_END = "10.70.0.150"
IN_POOL_IP = "10.70.0.120"


async def _user(db: AsyncSession) -> tuple[User, dict[str, str]]:
    user = User(
        username=f"u-{uuid.uuid4().hex[:8]}",
        email=f"{uuid.uuid4().hex[:8]}@example.com",
        display_name="Test",
        hashed_password=hash_password("x"),
        is_superadmin=True,
    )
    db.add(user)
    await db.flush()
    return user, {"Authorization": f"Bearer {create_access_token(str(user.id))}"}


async def _fixture(
    db: AsyncSession, *, with_pool: bool = True, with_scope: bool = True
) -> tuple[Subnet, DHCPScope | None, DHCPPool | None, DHCPServer]:
    space = IPSpace(name=f"sp-{uuid.uuid4().hex[:6]}", description="")
    db.add(space)
    await db.flush()
    block = IPBlock(space_id=space.id, network=CIDR, name="b")
    db.add(block)
    await db.flush()
    subnet = Subnet(space_id=space.id, block_id=block.id, network=CIDR, name="s")
    grp = DHCPServerGroup(name=f"g-{uuid.uuid4().hex[:6]}")
    db.add_all([subnet, grp])
    await db.flush()
    server = DHCPServer(name=f"kea-{uuid.uuid4().hex[:6]}", host="10.0.0.1", driver="kea")
    db.add(server)
    scope: DHCPScope | None = None
    pool: DHCPPool | None = None
    if with_scope:
        scope = DHCPScope(group_id=grp.id, subnet_id=subnet.id, name="scope-a")
        db.add(scope)
        await db.flush()
        if with_pool:
            pool = DHCPPool(
                scope_id=scope.id,
                name="pool-a",
                start_ip=POOL_START,
                end_ip=POOL_END,
                pool_type="dynamic",
            )
            db.add(pool)
            await db.flush()
    return subnet, scope, pool, server


# ── DHCP statics API: in-pool reservation is allowed ──────────────────────────


@pytest.mark.asyncio
async def test_in_pool_reservation_no_longer_409(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    _, h = await _user(db_session)
    _, scope, _, _ = await _fixture(db_session)
    assert scope is not None
    await db_session.commit()

    r = await client.post(
        f"/api/v1/dhcp/scopes/{scope.id}/statics",
        headers=h,
        json={"ip_address": IN_POOL_IP, "mac_address": "aa:bb:cc:dd:ee:01", "hostname": "printer"},
    )
    assert r.status_code == 201, r.text

    # It mirrored into IPAM as a static_dhcp row, back-linked to the reservation.
    ip_row = (
        await db_session.execute(
            select(IPAddress).where(IPAddress.address == IN_POOL_IP)
        )
    ).scalar_one()
    assert ip_row.status == "static_dhcp"
    assert ip_row.static_assignment_id is not None


@pytest.mark.asyncio
async def test_out_of_cidr_reservation_still_422(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    # The #619 subnet-CIDR check must survive the #631 removal of the pool check.
    _, h = await _user(db_session)
    _, scope, _, _ = await _fixture(db_session)
    assert scope is not None
    await db_session.commit()

    r = await client.post(
        f"/api/v1/dhcp/scopes/{scope.id}/statics",
        headers=h,
        json={"ip_address": "10.99.0.5", "mac_address": "aa:bb:cc:dd:ee:02", "hostname": "x"},
    )
    assert r.status_code == 422, r.text


# ── IPAM allocation inside a pool: soft warning, not a hard block ──────────────


@pytest.mark.asyncio
async def test_ipam_in_pool_allocation_warns_then_force(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    _, h = await _user(db_session)
    subnet, _, _, _ = await _fixture(db_session)
    await db_session.commit()

    body = {"address": IN_POOL_IP, "status": "allocated", "hostname": "host1"}
    r = await client.post(f"/api/v1/ipam/subnets/{subnet.id}/addresses", headers=h, json=body)
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail["requires_confirmation"] is True
    kinds = {w["kind"] for w in detail["warnings"]}
    assert "dynamic_pool" in kinds
    pool_w = next(w for w in detail["warnings"] if w["kind"] == "dynamic_pool")
    assert pool_w["pool_start"] == POOL_START
    assert pool_w["pool_end"] == POOL_END

    # Override with force → allocation succeeds (no reservation: status=allocated).
    r2 = await client.post(
        f"/api/v1/ipam/subnets/{subnet.id}/addresses",
        headers=h,
        json={**body, "force": True},
    )
    assert r2.status_code == 201, r2.text
    statics = (await db_session.execute(select(DHCPStaticAssignment))).scalars().all()
    assert statics == []


# ── IPAM static_dhcp auto-creates / tears down the reservation ────────────────


@pytest.mark.asyncio
async def test_ipam_static_dhcp_autocreates_reservation(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    _, h = await _user(db_session)
    subnet, scope, _, _ = await _fixture(db_session)
    assert scope is not None
    await db_session.commit()

    r = await client.post(
        f"/api/v1/ipam/subnets/{subnet.id}/addresses",
        headers=h,
        json={
            "address": IN_POOL_IP,
            "status": "static_dhcp",
            "hostname": "host1",
            "mac_address": "aa:bb:cc:dd:ee:10",
            "force": True,
        },
    )
    assert r.status_code == 201, r.text
    st = (await db_session.execute(select(DHCPStaticAssignment))).scalars().all()
    assert len(st) == 1
    assert str(st[0].ip_address) == IN_POOL_IP
    assert st[0].scope_id == scope.id
    ip_row = await db_session.get(IPAddress, uuid.UUID(r.json()["id"]))
    assert ip_row is not None
    assert ip_row.static_assignment_id == str(st[0].id)
    assert st[0].ip_address_id == ip_row.id


@pytest.mark.asyncio
async def test_ipam_static_dhcp_no_scope_is_noop(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    # A subnet with no DHCP scope keeps today's behavior: a plain static_dhcp row,
    # no reservation to attach it to.
    _, h = await _user(db_session)
    subnet, _, _, _ = await _fixture(db_session, with_scope=False)
    await db_session.commit()

    r = await client.post(
        f"/api/v1/ipam/subnets/{subnet.id}/addresses",
        headers=h,
        json={
            "address": "10.70.0.5",
            "status": "static_dhcp",
            "hostname": "host1",
            "mac_address": "aa:bb:cc:dd:ee:11",
        },
    )
    assert r.status_code == 201, r.text
    assert (await db_session.execute(select(DHCPStaticAssignment))).scalars().all() == []


@pytest.mark.asyncio
async def test_update_into_and_out_of_static_dhcp(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    _, h = await _user(db_session)
    subnet, scope, _, _ = await _fixture(db_session)
    assert scope is not None
    await db_session.commit()

    # Start allocated (force past the in-pool warning).
    r = await client.post(
        f"/api/v1/ipam/subnets/{subnet.id}/addresses",
        headers=h,
        json={"address": IN_POOL_IP, "status": "allocated", "hostname": "h", "force": True},
    )
    assert r.status_code == 201, r.text
    ip_id = r.json()["id"]
    assert (await db_session.execute(select(DHCPStaticAssignment))).scalars().all() == []

    # Transition into static_dhcp → reservation appears.
    r = await client.put(
        f"/api/v1/ipam/addresses/{ip_id}",
        headers=h,
        json={"status": "static_dhcp", "mac_address": "aa:bb:cc:dd:ee:20"},
    )
    assert r.status_code == 200, r.text
    st = (await db_session.execute(select(DHCPStaticAssignment))).scalars().all()
    assert len(st) == 1
    assert str(st[0].mac_address) == "aa:bb:cc:dd:ee:20"

    # MAC change → reservation updates in place (still one row).
    r = await client.put(
        f"/api/v1/ipam/addresses/{ip_id}",
        headers=h,
        json={"mac_address": "aa:bb:cc:dd:ee:21"},
    )
    assert r.status_code == 200, r.text
    st = (await db_session.execute(select(DHCPStaticAssignment))).scalars().all()
    assert len(st) == 1
    assert str(st[0].mac_address) == "aa:bb:cc:dd:ee:21"

    # Transition away → reservation removed.
    r = await client.put(
        f"/api/v1/ipam/addresses/{ip_id}",
        headers=h,
        json={"status": "allocated"},
    )
    assert r.status_code == 200, r.text
    assert (await db_session.execute(select(DHCPStaticAssignment))).scalars().all() == []


@pytest.mark.asyncio
async def test_delete_address_removes_reservation(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    _, h = await _user(db_session)
    subnet, scope, _, _ = await _fixture(db_session)
    assert scope is not None
    await db_session.commit()

    r = await client.post(
        f"/api/v1/ipam/subnets/{subnet.id}/addresses",
        headers=h,
        json={
            "address": IN_POOL_IP,
            "status": "static_dhcp",
            "hostname": "h",
            "mac_address": "aa:bb:cc:dd:ee:30",
            "force": True,
        },
    )
    assert r.status_code == 201, r.text
    assert len((await db_session.execute(select(DHCPStaticAssignment))).scalars().all()) == 1

    r = await client.delete(f"/api/v1/ipam/addresses/{r.json()['id']}?permanent=true", headers=h)
    assert r.status_code == 204, r.text
    assert (await db_session.execute(select(DHCPStaticAssignment))).scalars().all() == []


@pytest.mark.asyncio
async def test_ipam_mac_conflict_surfaces(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    # A MAC already reserved in the group can't be auto-reserved again — the
    # conflict is surfaced (not half-committed) even with force=true.
    _, h = await _user(db_session)
    subnet, scope, _, _ = await _fixture(db_session)
    assert scope is not None
    await db_session.commit()

    r = await client.post(
        f"/api/v1/dhcp/scopes/{scope.id}/statics",
        headers=h,
        json={"ip_address": "10.70.0.121", "mac_address": "aa:bb:cc:dd:ee:40", "hostname": "a"},
    )
    assert r.status_code == 201, r.text

    r = await client.post(
        f"/api/v1/ipam/subnets/{subnet.id}/addresses",
        headers=h,
        json={
            "address": IN_POOL_IP,
            "status": "static_dhcp",
            "hostname": "b",
            "mac_address": "aa:bb:cc:dd:ee:40",
            "force": True,
        },
    )
    assert r.status_code == 409, r.text
    assert "already reserved" in str(r.json()["detail"]).lower()


# ── Pool occupancy counts in-pool reservations ────────────────────────────────


async def _static(db: AsyncSession, scope: DHCPScope, last_octet: int) -> None:
    db.add(
        DHCPStaticAssignment(
            scope_id=scope.id,
            ip_address=f"10.70.0.{last_octet}",
            mac_address=f"02:00:00:00:01:{last_octet:02x}",
            hostname="",
        )
    )


@pytest.mark.asyncio
async def test_pool_occupancy_counts_offline_reservation(db_session: AsyncSession) -> None:
    _, scope, pool, server = await _fixture(db_session)
    assert scope is not None and pool is not None
    # One active lease + one reservation whose device is offline (no lease).
    db_session.add(
        DHCPLease(
            server_id=server.id,
            scope_id=scope.id,
            ip_address="10.70.0.110",
            mac_address="02:00:00:00:02:01",
            state="active",
        )
    )
    await _static(db_session, scope, 120)
    await db_session.flush()

    occ = await compute_pool_occupancy(db_session, pool)
    assert occ.assigned == 2  # lease + offline reservation both consume a slot

    batch = await compute_pool_occupancy_batch(db_session, [pool])
    assert batch[pool.id].assigned == 2


@pytest.mark.asyncio
async def test_pool_occupancy_dedupes_lease_and_reservation(db_session: AsyncSession) -> None:
    # A reservation whose device is currently leased is one slot, not two.
    _, scope, pool, server = await _fixture(db_session)
    assert scope is not None and pool is not None
    db_session.add(
        DHCPLease(
            server_id=server.id,
            scope_id=scope.id,
            ip_address="10.70.0.120",
            mac_address="02:00:00:00:03:01",
            state="active",
        )
    )
    await _static(db_session, scope, 120)
    await db_session.flush()

    occ = await compute_pool_occupancy(db_session, pool)
    assert occ.assigned == 1
    batch = await compute_pool_occupancy_batch(db_session, [pool])
    assert batch[pool.id].assigned == 1
