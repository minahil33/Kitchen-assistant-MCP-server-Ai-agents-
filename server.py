import asyncio
import os
import sys
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from groq import AsyncGroq, RateLimitError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel

import agent
import kitchen_mcp

BASE = Path(__file__).parent
INDEX = BASE / "static" / "index.html"
HOST = "127.0.0.1"
PORT = 8080
FEATURED_TTL = 600
FEATURED_COUNT = 6

app_state: dict = {
    "session": None,
    "client": None,
    "tools": None,
    "chats": {},
    "locks": {},
    "thumbs": {},
    "featured": (0.0, []),
}


class ChatIn(BaseModel):
    message: str
    session_id: str | None = None


class ResetIn(BaseModel):
    session_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Missing GROQ_API_KEY. Create a .env file and add your free key.")
    stack = AsyncExitStack()
    params = StdioServerParameters(command=sys.executable, args=[str(agent.SERVER_PATH)])
    read, write = await stack.enter_async_context(stdio_client(params))
    session = await stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
    mcp_tools = (await session.list_tools()).tools
    client = AsyncGroq()
    await agent.choose_models(client)
    app_state.update(
        session=session,
        client=client,
        tools=agent.mcp_tools_to_groq(mcp_tools),
    )
    print(f"MCP tools: {[t.name for t in mcp_tools]}")
    print(f"Groq models (in order): {' -> '.join(agent.MODEL_ORDER)}")
    print(f"ChefBot is ready: open http://localhost:{PORT} in your browser")
    try:
        yield
    finally:
        await stack.aclose()


app = FastAPI(title="ChefBot - AI Kitchen Assistant", lifespan=lifespan)


def turn_details(state: agent.ChatState, answer: str) -> tuple[list[str], list[tuple[str, str]]]:
    users = [i for i, m in enumerate(state.history) if m["role"] == "user"]
    turn = state.history[users[-1]:] if users else []
    tools_used, found = [], []
    for msg in turn:
        if msg["role"] == "assistant":
            tools_used += [tc["function"]["name"] for tc in msg.get("tool_calls") or []]
        if msg["role"] == "tool":
            content = msg["content"]
            found += agent.RECIPE_ID.findall(content) + agent.LISTED_RECIPE.findall(content)
            for line in content.splitlines():
                if line.startswith("Other matches"):
                    found += agent.OTHER_MATCH.findall(line)
    lowered = answer.lower()
    shown, seen = [], set()
    for name, mid in dict.fromkeys(found):
        if mid not in seen and name.lower() in lowered:
            seen.add(mid)
            shown.append((name, mid))
    shown.sort(key=lambda item: lowered.find(item[0].lower()))
    return list(dict.fromkeys(tools_used)), shown[:3]


async def meal_thumb(meal_id: str) -> str:
    cache = app_state["thumbs"]
    if meal_id not in cache:
        try:
            data = await kitchen_mcp._get(f"{kitchen_mcp.MEALDB}/lookup.php", {"i": meal_id}, tries=2)
            meals = kitchen_mcp._meals(data)
            cache[meal_id] = meals[0].get("strMealThumb") or "" if meals else ""
        except httpx.HTTPError:
            cache[meal_id] = ""
    return cache[meal_id]


@app.get("/")
async def home():
    return FileResponse(INDEX)


@app.post("/api/chat")
async def chat(body: ChatIn):
    session_id = body.session_id or uuid.uuid4().hex
    state = app_state["chats"].setdefault(session_id, agent.ChatState())
    lock = app_state["locks"].setdefault(session_id, asyncio.Lock())
    text = body.message.strip()[:1000]
    if not text:
        return {"session_id": session_id, "answer": "Please type a message.", "recipes": [], "tools": []}

    async with lock:
        saved = list(state.history)
        try:
            answer = await agent.run_turn(
                app_state["client"], app_state["session"], app_state["tools"], state, text
            )
        except RateLimitError as e:
            state.history = saved
            print(f"  [Groq limit] {str(e).splitlines()[0][:200]}")
            return {
                "session_id": session_id,
                "answer": agent.limit_message(e, agent.detect_lang(text)),
                "recipes": [],
                "tools": [],
            }
        except Exception as e:
            state.history = saved
            print(f"  [error] {e}")
            return {
                "session_id": session_id,
                "answer": agent.TEXT[agent.detect_lang(text)]["unfinished"],
                "recipes": [],
                "tools": [],
            }

    tools_used, shown = turn_details(state, answer)
    thumbs = await asyncio.gather(*(meal_thumb(mid) for _, mid in shown))
    recipes = [
        {"id": mid, "name": name, "thumb": thumb}
        for (name, mid), thumb in zip(shown, thumbs)
    ]
    return {"session_id": session_id, "answer": answer, "recipes": recipes, "tools": tools_used}


@app.post("/api/reset")
async def reset(body: ResetIn):
    app_state["chats"].pop(body.session_id, None)
    app_state["locks"].pop(body.session_id, None)
    return {"ok": True}


async def _random_meal() -> dict | None:
    try:
        meals = kitchen_mcp._meals(await kitchen_mcp._get(f"{kitchen_mcp.MEALDB}/random.php", tries=1))
    except httpx.HTTPError:
        return None
    return meals[0] if meals else None


@app.get("/api/featured")
async def featured():
    stamp, items = app_state["featured"]
    if items and time.time() - stamp < FEATURED_TTL:
        return items
    meals = await asyncio.gather(*(_random_meal() for _ in range(FEATURED_COUNT + 4)))
    picked, seen = [], set()
    for meal in meals:
        if not meal or meal["idMeal"] in seen or kitchen_mcp._blocked(meal):
            continue
        seen.add(meal["idMeal"])
        picked.append({
            "id": meal["idMeal"],
            "name": meal["strMeal"],
            "thumb": meal.get("strMealThumb") or "",
            "area": meal.get("strArea") or "",
            "category": meal.get("strCategory") or "",
        })
    picked = picked[:FEATURED_COUNT]
    if picked:
        app_state["featured"] = (time.time(), picked)
    return picked


async def main():
    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
    await uvicorn.Server(config).serve()


if __name__ == "__main__":
    asyncio.run(main())