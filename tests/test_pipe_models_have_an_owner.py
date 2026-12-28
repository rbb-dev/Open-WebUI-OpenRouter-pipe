from __future__ import annotations

import sys
import types
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import open_webui.models.models as owui_models
import open_webui.models.users as owui_users
import pytest
from sqlalchemy import Column, Text, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import declarative_base


@pytest.mark.asyncio
async def test_a_catalogue_pass_gives_the_pipes_ownerless_models_an_owner_and_new_ones_too(
    pipe_instance_async, monkeypatch
):
    pipe = pipe_instance_async
    Base = declarative_base()

    class Model(Base):
        __tablename__ = "model"
        id = Column(Text, primary_key=True)
        user_id = Column(Text)

    class User(Base):
        __tablename__ = "user"
        id = Column(Text, primary_key=True)

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def database(db=None):
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    lookalike = pipe.id.replace("_", "x", 1) + ".a"
    async with database() as session:
        session.add_all([User(id="admin-1"), User(id="user-2")])
        session.add_all([
            Model(id=f"{pipe.id}.a", user_id=""),
            Model(id=f"{pipe.id}.b", user_id="deleted-admin"),
            Model(id=f"{pipe.id}.c", user_id="user-2"),
            Model(id=f"{pipe.id}.d", user_id=None),
            Model(id=lookalike, user_id=""),
        ])
        await session.commit()

    inserted = AsyncMock(return_value=SimpleNamespace())
    owui_db = types.ModuleType("open_webui.internal.db")
    setattr(owui_db, "get_async_db_context", database)
    monkeypatch.setitem(sys.modules, "open_webui.internal", types.ModuleType("open_webui.internal"))
    monkeypatch.setitem(sys.modules, "open_webui.internal.db", owui_db)
    monkeypatch.setattr(owui_models, "Model", Model, raising=False)
    monkeypatch.setattr(owui_users, "User", User, raising=False)
    monkeypatch.setattr(
        owui_users.Users, "get_super_admin_user", AsyncMock(return_value=SimpleNamespace(id="admin-1")), raising=False
    )
    monkeypatch.setattr(owui_models.Models, "insert_new_model", inserted)
    manager = pipe._ensure_catalog_manager()
    monkeypatch.setattr(manager, "_fetch_frontend_model_catalog", AsyncMock(return_value=None))
    try:
        await manager._sync_model_metadata_to_owui(
            [{"id": "vendor.new-model", "original_id": "vendor/new-model", "name": "New model",
              "capabilities": {"vision": True}}],
            pipe_identifier=pipe.id,
        )
        async with database() as session:
            rows = (await session.execute(select(Model.id, Model.user_id))).all()
            owners = {model_id: owner_id for model_id, owner_id in rows}
    finally:
        await engine.dispose()

    assert owners == {
        f"{pipe.id}.a": "admin-1",
        f"{pipe.id}.b": "admin-1",
        f"{pipe.id}.c": "user-2",
        f"{pipe.id}.d": "admin-1",
        lookalike: "",
    }
    assert [call.kwargs["user_id"] for call in inserted.await_args_list] == ["admin-1"]
