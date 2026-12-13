"""
title: OR Web Tools
author: Open-WebUI-OpenRouter-pipe
author_url: https://github.com/rbb-dev/Open-WebUI-OpenRouter-pipe
id: openrouter_web_tools
description: Configures OpenRouter server tools (web search, web fetch, datetime, advisor, subagent, model search) for the OpenRouter pipe.
version: 0.1.0
license: MIT
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

_ADAPTERS: dict = {}


def _adapters_for(cls: type) -> dict:
    return _ADAPTERS.setdefault(cls, {})


try:
    from open_webui.env import SRC_LOG_LEVELS
except Exception:  # noqa: BLE001 - open_webui.env does filesystem work on import
    SRC_LOG_LEVELS = {}

OWUI_OPENROUTER_PIPE_MARKER = "openrouter_pipe:web_tools_filter:v1"


class Filter:
    toggle = True

    class Valves(BaseModel):
        @model_validator(mode="before")
        @classmethod
        def _keep_what_still_fits(cls, data: Any) -> Any:
            """Drop stored values the model no longer publishes, keep the rest.

            These fields track a live contract, so a provider joining the model can
            narrow a range or remove a ratio while a value the user chose earlier is
            still stored. Open WebUI builds this class from that stored dict and passes
            no valves at all if construction raises -- so one stale entry silently threw
            away every other choice the user had made.
            """
            if not isinstance(data, dict):
                return data
            kept = {}
            table = _adapters_for(cls)
            for name in data:
                field = cls.model_fields.get(name)
                if field is None:
                    continue
                adapter = table.get(name)
                if adapter is None:
                    metadata = field.metadata
                    annotated = (
                        Annotated[(field.annotation, *metadata)]
                        if metadata
                        else field.annotation
                    )
                    adapter = table[name] = TypeAdapter(annotated)
                try:
                    adapter.validate_python(data[name])
                except ValidationError:
                    continue
                kept[name] = data[name]
            return kept

        priority: int = Field(
            default=0,
            description="Priority level for the filter operations.",
        )
        WEB_SEARCH_ENGINE: Literal["auto", "native", "exa", "firecrawl", "parallel", "perplexity"] = Field(
            default="exa",
            description="Web search backend. exa returns an excerpt for every result, which the pipe shows on the search card and keeps for later turns; OpenRouter bills a fee per search. auto lets OpenRouter choose the model provider's own search where it has one, otherwise Exa, and native prefers the provider's own search; either runs the provider's search only when web search is the only OpenRouter tool on the request, and with the date and time tool (on by default) or web fetch also on, OpenRouter searches with Exa. Anthropic's own search returns an excerpt only for the pages its answer cites, so the other results reach later turns as links. parallel and perplexity return an excerpt for every result. firecrawl needs your own key. Engine behaviour was measured through OpenRouter with Claude Haiku 5.5: each engine on 2026-10-16, one search on each, and the effect of the other tools on 2026-10-17.",
        )
        WEB_SEARCH_MAX_RESULTS: int = Field(
            default=5,
            ge=1,
            le=25,
            description="Maximum number of search results per query.",
        )
        WEB_SEARCH_MAX_TOTAL_RESULTS: int = Field(
            default=0,
            ge=0,
            description="Cap on total search results across all queries in one request. 0 means no cap.",
        )
        WEB_SEARCH_MAX_CHARACTERS: int = Field(
            default=0,
            ge=0,
            le=100000,
            description="Max characters of content per search result (1-100000). 0 means no cap. Takes precedence over context size when set.",
        )
        WEB_SEARCH_ALLOWED_DOMAINS: str = Field(
            default="",
            description="Comma-separated list of domains to restrict search results to. Empty means no restriction.",
        )
        WEB_SEARCH_EXCLUDED_DOMAINS: str = Field(
            default="",
            description="Comma-separated list of domains to exclude from search results.",
        )
        WEB_FETCH_ENGINE: Literal["auto", "native", "exa", "openrouter", "firecrawl", "parallel"] = Field(
            default="exa",
            description="Web fetch backend. exa reads web pages and PDFs and returns readable text that the pipe shows as a card and keeps as a record for later turns; OpenRouter bills a small fee per fetch. auto lets OpenRouter choose the model provider's own fetch where it has one, otherwise Exa; Anthropic's own fetch returns nothing for the pipe to show or keep, so it leaves no card and no record for later turns. native prefers the provider's own fetch. openrouter fetches the page directly; it returned raw HTML and refused a PDF. firecrawl needs your own key. parallel uses Parallel. Engine behaviour was measured through OpenRouter on 2026-10-17 with Claude Haiku 5.5, on one PDF and one very long web page.",
        )
        WEB_FETCH_MAX_USES: int = Field(
            default=0,
            ge=0,
            description="Maximum number of URL fetches per request. 0 means no limit.",
        )
        WEB_FETCH_MAX_CONTENT_TOKENS: int = Field(
            default=30000,
            ge=0,
            description="Maximum tokens of one fetched page to return to the model; a longer page is cut at its end. 0 means no limit. OpenRouter documents that the exa, parallel, firecrawl and openrouter engines apply it and that the provider's own fetch does not. A very low limit makes the model fetch the same page again to find what it needs (seen with a limit of 5000). Whatever this is set to, the pipe keeps at most 150000 characters of any page in the card and in its own copy.",
        )
        WEB_FETCH_ALLOWED_DOMAINS: str = Field(
            default="",
            description="Comma-separated list of domains allowed for fetching. Empty means allow all.",
        )
        WEB_FETCH_BLOCKED_DOMAINS: str = Field(
            default="",
            description="Comma-separated list of domains blocked from fetching.",
        )
        ADVISOR_MODEL: str = Field(
            default="",
            description="Advisor model to consult (any OpenRouter model). Empty uses the chat's own model. Users who switch the advisor on need access to this model in Open WebUI; without it their request stops with a message.",
        )
        SUBAGENT_MODEL: str = Field(
            default="",
            description="Worker model for delegated subagent tasks. Empty uses the chat's own model. Users who switch the subagent on need access to this worker model in Open WebUI; without it their request stops with a message.",
        )
        SERVER_TOOLS_MAX_COST_USD: float = Field(
            default=0.0,
            ge=0,
            description="Cap cumulative server-tool loop cost per request in USD. 0 means no cap. The cap is sent only while an openrouter: server tool is on the request. One request is one call the pipe makes, and an internal Fusion turn is one call per panel member plus the judge and the synthesis, each sent the whole cap, so the ceiling for the turn is that multiple.",
        )

    class UserValves(BaseModel):
        @model_validator(mode="before")
        @classmethod
        def _keep_what_still_fits(cls, data: Any) -> Any:
            """Drop stored values the model no longer publishes, keep the rest.

            These fields track a live contract, so a provider joining the model can
            narrow a range or remove a ratio while a value the user chose earlier is
            still stored. Open WebUI builds this class from that stored dict and passes
            no valves at all if construction raises -- so one stale entry silently threw
            away every other choice the user had made.
            """
            if not isinstance(data, dict):
                return data
            kept = {}
            table = _adapters_for(cls)
            for name in data:
                field = cls.model_fields.get(name)
                if field is None:
                    continue
                adapter = table.get(name)
                if adapter is None:
                    metadata = field.metadata
                    annotated = (
                        Annotated[(field.annotation, *metadata)]
                        if metadata
                        else field.annotation
                    )
                    adapter = table[name] = TypeAdapter(annotated)
                try:
                    adapter.validate_python(data[name])
                except ValidationError:
                    continue
                kept[name] = data[name]
            return kept

        WEB_SEARCH: bool = Field(
            default=True,
            description="Enable OpenRouter web search for you.",
        )
        WEB_SEARCH_CONTEXT_SIZE: Literal["low", "medium", "high"] = Field(
            default="medium",
            description="Amount of search context to include (low saves tokens, high is more thorough).",
        )
        WEB_SEARCH_LOCATION_CITY: str = Field(
            default="",
            description="City for location-aware search results.",
        )
        WEB_SEARCH_LOCATION_REGION: str = Field(
            default="",
            description="Region/state for location-aware search results.",
        )
        WEB_SEARCH_LOCATION_COUNTRY: str = Field(
            default="",
            description="Country code (e.g. AU, US) for location-aware search results.",
        )
        WEB_SEARCH_LOCATION_TIMEZONE: str = Field(
            default="",
            description="Timezone (e.g. Australia/Sydney) for location-aware search results.",
        )
        WEB_FETCH: bool = Field(
            default=False,
            description="Enable OpenRouter web fetch (URL reading) for you.",
        )
        DATETIME: bool = Field(
            default=True,
            description="Enable OpenRouter datetime tool for you (free, no extra cost).",
        )
        DATETIME_TIMEZONE: str = Field(
            default="",
            description="Timezone for the datetime tool (e.g. Australia/Sydney). Empty uses UTC.",
        )
        ADVISOR: bool = Field(
            default=False,
            description="Enable the OpenRouter advisor tool (consult a higher-intelligence model mid-generation).",
        )
        SUBAGENT: bool = Field(
            default=False,
            description="Enable the OpenRouter subagent tool (delegate tasks to a worker model an admin chooses).",
        )
        SEARCH_MODELS: bool = Field(
            default=False,
            description="Enable the OpenRouter model-search tool (let the model search the OpenRouter catalog).",
        )

    def __init__(self) -> None:
        self.log = logging.getLogger("openrouter.web.tools")
        self.log.setLevel(SRC_LOG_LEVELS.get("OPENAI", logging.INFO))
        self.toggle = True
        self.valves = self.Valves()

    @staticmethod
    def _csv_list(value: str) -> list[str]:
        if not isinstance(value, str):
            return []
        return [item.strip() for item in value.split(",") if item.strip()]

    async def inlet(
        self,
        body: dict[str, Any],
        __metadata__: dict[str, Any] | None = None,
        __user__: dict[str, Any] | None = None,
        __model__: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(body, dict):
            return body
        if __metadata__ is not None and not isinstance(__metadata__, dict):
            return body

        user_valves = None
        if isinstance(__user__, dict):
            user_valves = __user__.get("valves")
        if not isinstance(user_valves, BaseModel) or user_valves.__class__.__module__ != self.UserValves.__module__:
            user_valves = self.UserValves()
        elif not isinstance(user_valves, self.UserValves):
            try:
                user_valves = self.UserValves.model_validate(user_valves.model_dump(exclude_unset=True))
            except Exception:  # noqa: BLE001 - values that fail to validate fall back to defaults
                user_valves = self.UserValves()

        prev_pipe_meta = __metadata__.get("openrouter_pipe") if isinstance(__metadata__, dict) else None
        prev_st = prev_pipe_meta.get("server_tools") if isinstance(prev_pipe_meta, dict) else None
        server_tools: dict[str, Any] = dict(prev_st) if isinstance(prev_st, dict) else {}
        suppress_owui_web_search = False

        if user_valves.WEB_SEARCH:
            ws_params: dict[str, Any] = {}
            ws_params["engine"] = self.valves.WEB_SEARCH_ENGINE
            ws_params["max_results"] = self.valves.WEB_SEARCH_MAX_RESULTS
            if self.valves.WEB_SEARCH_MAX_TOTAL_RESULTS > 0:
                ws_params["max_total_results"] = self.valves.WEB_SEARCH_MAX_TOTAL_RESULTS
            if self.valves.WEB_SEARCH_MAX_CHARACTERS > 0:
                ws_params["max_characters"] = self.valves.WEB_SEARCH_MAX_CHARACTERS
            ws_params["search_context_size"] = user_valves.WEB_SEARCH_CONTEXT_SIZE
            allowed = self._csv_list(self.valves.WEB_SEARCH_ALLOWED_DOMAINS)
            if allowed:
                ws_params["allowed_domains"] = allowed
            excluded = self._csv_list(self.valves.WEB_SEARCH_EXCLUDED_DOMAINS)
            if excluded:
                ws_params["excluded_domains"] = excluded
            location: dict[str, str] = {}
            if user_valves.WEB_SEARCH_LOCATION_CITY:
                location["city"] = user_valves.WEB_SEARCH_LOCATION_CITY
            if user_valves.WEB_SEARCH_LOCATION_REGION:
                location["region"] = user_valves.WEB_SEARCH_LOCATION_REGION
            if user_valves.WEB_SEARCH_LOCATION_COUNTRY:
                location["country"] = user_valves.WEB_SEARCH_LOCATION_COUNTRY
            if user_valves.WEB_SEARCH_LOCATION_TIMEZONE:
                location["timezone"] = user_valves.WEB_SEARCH_LOCATION_TIMEZONE
            if location:
                ws_params["user_location"] = location
            server_tools["web_search"] = ws_params
            suppress_owui_web_search = True

        if user_valves.WEB_FETCH:
            wf_params: dict[str, Any] = {}
            wf_params["engine"] = self.valves.WEB_FETCH_ENGINE
            if self.valves.WEB_FETCH_MAX_USES > 0:
                wf_params["max_uses"] = self.valves.WEB_FETCH_MAX_USES
            if self.valves.WEB_FETCH_MAX_CONTENT_TOKENS > 0:
                wf_params["max_content_tokens"] = self.valves.WEB_FETCH_MAX_CONTENT_TOKENS
            allowed = self._csv_list(self.valves.WEB_FETCH_ALLOWED_DOMAINS)
            if allowed:
                wf_params["allowed_domains"] = allowed
            blocked = self._csv_list(self.valves.WEB_FETCH_BLOCKED_DOMAINS)
            if blocked:
                wf_params["blocked_domains"] = blocked
            server_tools["web_fetch"] = wf_params

        if user_valves.DATETIME:
            dt_params: dict[str, Any] = {}
            if user_valves.DATETIME_TIMEZONE:
                dt_params["timezone"] = user_valves.DATETIME_TIMEZONE
            server_tools["datetime"] = dt_params

        if user_valves.ADVISOR:
            adv_params: dict[str, Any] = {}
            if self.valves.ADVISOR_MODEL:
                adv_params["model"] = self.valves.ADVISOR_MODEL
            server_tools["advisor"] = adv_params

        if user_valves.SUBAGENT:
            sub_params: dict[str, Any] = {}
            if self.valves.SUBAGENT_MODEL:
                sub_params["model"] = self.valves.SUBAGENT_MODEL
            server_tools["subagent"] = sub_params

        if user_valves.SEARCH_MODELS:
            server_tools["chat_search_models"] = {}

        if server_tools and isinstance(__metadata__, dict):
            prev_pipe_meta = __metadata__.get("openrouter_pipe")
            pipe_meta = dict(prev_pipe_meta) if isinstance(prev_pipe_meta, dict) else {}
            __metadata__["openrouter_pipe"] = pipe_meta
            pipe_meta["server_tools"] = server_tools
            if self.valves.SERVER_TOOLS_MAX_COST_USD > 0:
                pipe_meta["stop_server_tools_when"] = [
                    {"type": "max_cost", "max_cost_in_dollars": self.valves.SERVER_TOOLS_MAX_COST_USD}
                ]

        if suppress_owui_web_search:
            features = body.get("features")
            if not isinstance(features, dict):
                features = {}
                body["features"] = features
            features["web_search"] = False

        return body
