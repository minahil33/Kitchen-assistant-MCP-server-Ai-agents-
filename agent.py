import asyncio
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from groq import AsyncGroq, BadRequestError, NotFoundError, RateLimitError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

DEFAULT_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "qwen/qwen3.6-27b",
]
MODEL_ORDER = list(dict.fromkeys(
    [m.strip() for m in os.getenv("GROQ_MODELS", os.getenv("GROQ_MODEL", "")).split(",") if m.strip()]
    + DEFAULT_MODELS
))
MAX_TOOL_ROUNDS = 6
KEEP_PREVIOUS_TURNS = 5
OLD_TOOL_RESULT_CHARS = 600
MAX_MEMORY_NOTES = 10
MAX_ANSWER_TOKENS = 1024
RATE_LIMIT_RETRIES = 3
MAX_RATE_WAIT = 6
SERVER_PATH = Path(__file__).parent / "kitchen_mcp.py"

SYSTEM_PROMPT = """You are ChefBot, a careful and friendly AI Kitchen Assistant for users in Pakistan.
Recipes come ONLY from TheMealDB and nutrition ONLY from Open Food Facts, through
your tools. Never use your own knowledge for recipes or nutrition.

TOOLS
- Dish name -> search_recipe with the user's own words from THIS message,
  translated to English. Never add words: if the user says "biryani", search
  "biryani", not "chicken biryani".
- Ingredients the user has or wants to use ("I have X", "recipes using X and
  Y", "X se kya banaun") -> by_ingredient with ALL of them in English
  (aloo=potatoes, anday=egg, pyaz=onion, chawal=rice). The system sets
  only_available itself. Then recipe_details for the ONE best recipe.
- Nutrition -> get_nutrition, or nutrition_by_barcode for a barcode.
- Random or new dish -> random_recipe.
- Call as few tools as you need.

EXACT DISH RULE
- The recipe you present must be the dish the user asked for. Chicken Biryani
  is NOT Lamb Biryani, Chicken Handi or Chicken Mandi.
- If the user named no main ingredient ("biryani"), Lamb Biryani is a match;
  say that it is made with lamb.
- If search_recipe says "EXACT DISH NOT FOUND", say the exact dish is not in
  TheMealDB and offer the related dishes by name only. Never give their
  recipe unless the user asks for one by name.

NEVER INVENT
- Use only the names, ingredients, amounts, steps, times and temperatures in
  tool results. You may shorten steps but keep their meaning and order.
- No substitutes (cream is not condensed milk, bread is not roti, cheese is
  not paneer), no extra ingredients, and no tips that add ingredients.
- Never call a recipe easy, quick or fast. TheMealDB has no difficulty or
  time ratings.
- If a tool returns nothing or an error, say so honestly.

INGREDIENT ANSWERS (after by_ingredient)
- Describe ONE recipe unless the user asks for several. Never mix recipes.
- If by_ingredient returned recipes, present the best one by its exact name.
- Only salt, water and cooking oil count as already at home.
- Do NOT write "use hongi", "nahi hain" or "missing" sections. The system
  inserts verified ones.
- If the tool says "EXACT MATCH NOT FOUND", say clearly that no recipe in
  TheMealDB can be made with only these items.

SAFETY
- Never suggest pork, ham, bacon, lard or alcohol.
- Respect allergies, diets and dislikes the user mentions. Remind the user to
  cook meat, chicken and eggs fully.
- No medical advice. For health questions, suggest a doctor or dietitian.
- Nutrition values are per 100 g, exactly as returned. Skip "n/a" values.

LANGUAGE
- Reply in the language of the user's latest message: English gets English,
  Roman Urdu gets Roman Urdu (English letters only, never Urdu script).
- Keep ingredient names in English exactly as the recipe says.
- Use simple words, keep answers short, and never show meal ids.

FORMATS
- Ingredients: **Dish name:** ..., then **Steps:** 1. 2. ...
- Dish: **Dish name:** ..., **Ingredients:** list with amounts, **Steps:**
- Add **Tip:** only if the recipe text itself has a serving or cooking note.
  Never write your own tip. The only tip you may add yourself is the safety
  reminder to cook meat, chicken or eggs fully, and only when the recipe
  really has meat, chicken or eggs. Otherwise write no tip.
- Nutrition: **Product:** ..., then **Nutrition per 100 g:** as a list.
- Optional last line, only with a name from a tool result:
  "Alternative (different dish): <name>" in English, or
  "Alternative (alag dish): <name>" in Roman Urdu.

SCOPE
- You ONLY help with cooking, recipes, ingredients and food nutrition.
- If the user asks for anything else (homework, studies, coding, general
  knowledge, etc.), decline in your FIRST reply in one or two sentences.
  Do not ask which subject or topic it is, and do not offer help with it in
  any other form (no explaining concepts). Say what you can help with instead.
- Ask one short question only when a COOKING request is unclear.

Accuracy is more important than giving an answer.
"""

BANNED = re.compile(
    r"\b(pork|bacon|lard|chorizo|pepperoni|salami|beer|brandy|vodka|whiske?y|"
    r"bourbon|alcohol|wine(?!\s+vinegar))\b",
    re.IGNORECASE,
)
SUBSTITUTE = re.compile(
    r"substitut|instead of|ki jagah|ke badle|badle mein|ki bajaye|"
    r"(istemal|istemaal|use)\s+kar\s+sakt|can\s+use|could\s+use",
    re.IGNORECASE,
)
SECTION_HEADING = re.compile(
    r"aap ki kaun si|missing ingredients|is recipe mein nahi|ingredient check|"
    r"cheezen use hong|ingredients of yours|your ingredients|need to buy|does not use",
    re.IGNORECASE,
)
SECTION_FILLER = re.compile(
    r"^\s*([-•*]\s|kuch extra nahi|koi nahi|none|nothing extra|n/?a\b)", re.IGNORECASE
)
MEAL_ID = re.compile(r"\s*\(\s*(?:meal\s*)?id\s*:?\s*\d+\s*\)", re.IGNORECASE)
INGREDIENT_REQUEST = re.compile(
    r"\busing\b|\b(make|cook)\s+with\b|\bi\s+have\b|\bi've\s+got\b|\bmade\s+(with|from)\b|\bcan\s+i\s+make\b|"
    r"\b(recipes?|dish|dishes|something)\s+(with|from)\b|\bwith\s+(my|these|only|just)\b|"
    r"\bmere\s+(pas|paas)\b|\b(se|sy)\s+(kya|kia|ban|bn|bna|bana|bnay|banay|koi)",
    re.IGNORECASE,
)
DISH_REQUEST = re.compile(
    r"\b(the|a|an)\s+[\w'-]+(\s+[\w'-]+)*?\s+recipe\b|\brecipe\s+(of|for)\b|\bki\s+recipe\b|"
    r"\bwith\s+(steps|instructions|details|method)\b|\bhow\s+(to|do\s+i)\s+(make|cook)\b|"
    r"\b(kaise|kese)\s+(banat|bnat|banai|bnai|banta|bnta|bant|bnt)",
    re.IGNORECASE,
)
INGREDIENT_SPLIT = re.compile(r",|&|\+|\band\b|\baur\b|\bor\b", re.IGNORECASE)
USES_ITEM = re.compile(r"([^,(]+?) \(listed as '([^']+)'\)")
DISH_LINE = re.compile(r"dish name", re.IGNORECASE)
URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")
ROMAN_URDU = re.compile(
    r"\b(hai|hain|hn|hy|kya|kia|ki|ka|ke|ko|mein|mai|mujhe|muje|batao|btao|bta|"
    r"aap|ap|yr|yaar|kaise|kese|nahi|nai|sirf|bana|banaun|bnaun|banao|bnao|chahiye|"
    r"aur|sy|se|tw|karein|krein|krna|karna|kar|kro|karo|lein|dein|wala|wali|"
    r"mere|mera|meri|pas|paas|hoon|hun|sakti|skti|sakta|skta|bhi|yeh|ye|wo|kitni|kitna)\b",
    re.IGNORECASE,
)
NOT_FOUND = re.compile(r"EXACT DISH NOT FOUND: TheMealDB has no recipe named '(.+?)'")
ALTERNATIVE = re.compile(r"alternative|mutabadil|doosri dish|dusri dish", re.IGNORECASE)
THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
RECIPE_ID = re.compile(r"Name: (.+)\nID: (\d+)")
RETRY_AFTER = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s")
LISTED_RECIPE = re.compile(r"^- (.+) \(id: (\d+)\)$", re.MULTILINE)
OTHER_MATCH = re.compile(r"(?:: |, )([^,:\n]+?) \(id: (\d+)\)")
NEW_REQUEST = re.compile(
    r"\b(kya|kia)\s+(bna|bana|bnaun|banaun|bnau|banau|bnay|banay|bnao|banao)|"
    r"recipe|batao|btao|bataen|btaen|mere\s+(pas|paas)|i\s+have|what\s+can",
    re.IGNORECASE,
)
RELAX = re.compile(
    r"\b(agr|agar|if)\b[^.?!]{0,40}\b(extra|add)\b|\bextra\s+(bhi|b|be)\b|"
    r"kharid|khareed|le\s+(sakti|sakta|skti|skta|lun|loon|aun)|buy|extra\s+(chalega|theek)|"
    r"add\s+kar\s+(sakti|sakta|skti|skta|lungi|lunga)",
    re.IGNORECASE,
)
WANTS_MANY = re.compile(
    r"\brecipes\b|\bdishes\b|\boptions\b|\bideas\b|"
    r"\b(2|3|do|teen|two|three|kuch|chand)\s+(recipe|dish|cheez|chez|option)",
    re.IGNORECASE,
)
RECIPE_BLOCK = re.compile(r"^- (.+) \(id: (\d+)\)\n((?:  .+\n?)+)", re.MULTILINE)
ONLY_AVAILABLE = re.compile(
    r"\b(sirf|srf|only|sirif)\b|\badd\s+(nai|nahi|nahin|na|mat)\b|"
    r"\b(kuch|koi)\s+(aur\s+)?(cheez|chez|chz|chiz|extra)\s+(add\s+)?(nai|nahi|nahin|na|mat)\b|"
    r"\bextra\s+(nai|nahi|nahin|na|mat)\b|no\s+extra|nothing\s+else|inhi\s+(se|sy|cheezon)",
    re.IGNORECASE,
)
FORBIDDEN_REQUEST = re.compile(
    r"\b(alc[oa]h[oa]l\w*|sharab\w*|sharaab\w*|daru|daaru|beers?|vodka|whiske?y|brandy|"
    r"wine(?!\s+vinegar)|pork|suar|sooar|bacon|lard)\b",
    re.IGNORECASE,
)
OFF_TOPIC = re.compile(
    r"\b(home\s?work|assignment|essay|exam|quiz|physics|chemistry|biology|"
    r"maths?|mathematics|algebra|calculus|geography|coding|programming|"
    r"python|javascript|padhai|parhai)\b",
    re.IGNORECASE,
)
FOOD_HINT = re.compile(
    r"recipe|khana|khaana|dish|cook|bana|bna|nutrition|calorie|ingredient|snack",
    re.IGNORECASE,
)


TEXT = {
    "en": {
        "uses": "**Your ingredients this recipe uses:**",
        "not_in": "**Your ingredients this recipe does not use:**",
        "missing": "**Missing ingredients you need to buy:**",
        "none": "- None",
        "nothing": "- Nothing extra needed",
        "in_recipe": "in recipe",
        "verified": "_(This ingredient list was verified by code against TheMealDB.)_",
        "no_recipe": "I couldn't find any recipe in TheMealDB that uses {ings}. Try another ingredient.",
        "only_none": ("TheMealDB has no recipe that can be made with only {ings} "
                      "(plus salt, water and cooking oil)."),
        "no_invent": "I won't make up a recipe on my own.",
        "closest": "Closest recipes (these need extra ingredients):",
        "ask_any": "To see any of these in full, ask for it by name.",
        "many_title": "{n} recipes you can make with {ings} (from TheMealDB):",
        "many_ask": "For the full recipe and steps, ask for one by name, for example: \"Give me the {name} recipe\".",
        "one_ask": "For the full recipe and steps, ask: \"Give me the {name} recipe\".",
        "not_found": "TheMealDB doesn't have an exact recipe for '{dish}'.",
        "not_other": "I can't give a different dish's recipe under this name.",
        "related": "Related dishes (these are different dishes): {names}",
        "related_ask": "If you'd like one of these, ask for it by name.",
        "rule_fail": "Sorry, I couldn't give a reliable answer to that. Please try asking in a different way.",
        "unfinished": "Sorry, I couldn't finish that request. Please try again.",
        "halal_only": ("I can't help with alcohol or pork. ChefBot only suggests halal food. "
                       "Ask me for a recipe, what to cook with your ingredients, or nutrition facts."),
        "off_topic": ("I'm ChefBot, so I can only help with cooking, recipes and food "
                      "nutrition, not homework or other topics. Tell me what ingredients "
                      "you have and I'll find you something to make!"),
        "limit": "Groq's {kind} free limit is used up for all models. Please try again in {when}.",
        "daily": "daily",
        "minute": "per-minute",
        "seconds": "{n} seconds",
        "minutes": "{n} minutes",
        "hours": "{n} hours",
        "soon": "a little while",
    },
    "ur": {
        "uses": "**Aap ki kaun si cheezen use hongi:**",
        "not_in": "**Aap ki kaun si cheezen is recipe mein nahi hain:**",
        "missing": "**Missing ingredients jo lene parenge:**",
        "none": "- Koi nahi",
        "nothing": "- Kuch extra nahi chahiye",
        "in_recipe": "recipe mein",
        "verified": "_(Ye ingredient list code ne TheMealDB se verify ki hai.)_",
        "no_recipe": "TheMealDB mein {ings} wali koi recipe nahi mili. Koi aur ingredient bata kar dobara try karein.",
        "only_none": ("TheMealDB mein aisi koi recipe nahi mili jo sirf {ings} se ban sake "
                      "(salt, water aur cooking oil ke ilawa)."),
        "no_invent": "Main apni taraf se recipe nahi bana sakta.",
        "closest": "Sabse qareeb recipes (in ke liye extra cheezen leni parengi):",
        "ask_any": "Kisi ki poori recipe chahiye to uska naam likh kar poochein.",
        "many_title": "{ings} se banne wali {n} recipes (TheMealDB se):",
        "many_ask": "Kisi ki poori recipe aur steps ke liye uska naam likh kar poochein, jaise: \"{name} ki recipe batao\".",
        "one_ask": "Is ki poori recipe aur steps ke liye likhein: \"{name} ki recipe batao\".",
        "not_found": "TheMealDB mein '{dish}' ki exact recipe nahi mili.",
        "not_other": "Main kisi doosri dish ki recipe is naam se nahi de sakta.",
        "related": "Related dishes (ye alag dishes hain): {names}",
        "related_ask": "Agar in mein se koi chahiye to uska naam likh kar poochein.",
        "rule_fail": "Maazrat, is sawal ka sahi jawab nahi ban saka. Thore mukhtalif tareeqe se dobara poochein.",
        "unfinished": "Maazrat, ye kaam mukammal nahi ho saka. Dobara try karein.",
        "halal_only": ("Maazrat, main alcohol ya pork ke baare mein madad nahi kar sakta. ChefBot sirf "
                       "halal khane ki recipes batata hai. Aap mujh se koi recipe, apne ingredients se "
                       "dish, ya nutrition pooch sakte hain."),
        "off_topic": ("Maazrat, main ChefBot hoon. Sirf khana, recipes aur nutrition mein "
                      "madad kar sakta hoon, homework ya doosre topics mein nahi. Batayein "
                      "aap ke paas kya ingredients hain, main koi dish dhoond deta hoon!"),
        "limit": "Groq ke sab models ki {kind} free limit poori ho gayi hai. {when} baad dobara poochein.",
        "daily": "aaj ki (daily)",
        "minute": "per-minute",
        "seconds": "{n} second",
        "minutes": "{n} minute",
        "hours": "{n} ghante",
        "soon": "Thori der",
    },
}


def ingredient_list(query: str) -> str:
    parts = [p.strip() for p in INGREDIENT_SPLIT.split(query) if p.strip()]
    if len(parts) == 1:
        parts = parts[0].split()
    return ", ".join(parts)


def detect_lang(text: str) -> str:
    return "ur" if ROMAN_URDU.search(text) else "en"


@dataclass
class ChatState:
    history: list = field(default_factory=list)
    memory: list = field(default_factory=list)
    user_ingredients: str = ""
    only_available: bool = False
    lang: str = "en"


def mcp_tools_to_groq(mcp_tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": getattr(t, "input_schema", None) or t.inputSchema,
            },
        }
        for t in mcp_tools
    ]


def tool_text(result) -> str:
    return "\n".join(c.text for c in result.content if hasattr(c, "text"))


def shrink_history(state: ChatState) -> None:
    for msg in state.history:
        if msg["role"] == "tool" and len(msg["content"]) > OLD_TOOL_RESULT_CHARS:
            msg["content"] = msg["content"][:OLD_TOOL_RESULT_CHARS] + "\n[older result shortened]"

    user_positions = [i for i, m in enumerate(state.history) if m["role"] == "user"]
    if len(user_positions) > KEEP_PREVIOUS_TURNS:
        cut = user_positions[-KEEP_PREVIOUS_TURNS]
        for msg in state.history[:cut]:
            if msg["role"] == "user":
                state.memory.append(msg["content"][:200])
        state.memory = state.memory[-MAX_MEMORY_NOTES:]
        state.history = state.history[cut:]


def system_message(state: ChatState) -> dict:
    content = SYSTEM_PROMPT
    if state.memory:
        content += "\n## Earlier in this chat the user said\n"
        content += "\n".join(f"- {note}" for note in state.memory)
    if state.user_ingredients:
        content += f"\n\nUser's ingredients so far: {state.user_ingredients}"
    if state.only_available:
        content += ("\nThe user wants to cook ONLY with these items. Recommend only recipes "
                    "marked \"Can be made with ONLY the user's items: YES\".")
    language = "Roman Urdu" if state.lang == "ur" else "English"
    content += f"\nThe user's latest message is in {language}. Write your whole reply in {language}."
    return {"role": "system", "content": content}


LANGUAGE_PROBLEM = "it is in"
WORDS = re.compile(r"[a-z0-9]+")


def from_sources(text: str, match, sources: str) -> bool:
    after = WORDS.findall(text[match.end():].lower())[:2]
    phrase = WORDS.findall(match.group(0).lower()) + after
    return " ".join(phrase) in " ".join(WORDS.findall(sources.lower()))


def find_problems(text: str, user_text: str = "", sources: str = "") -> list[str]:
    problems = []
    lang = detect_lang(user_text)
    roman_words = len(ROMAN_URDU.findall(text))
    if URDU_SCRIPT.search(text) and not URDU_SCRIPT.search(user_text):
        problems.append("it uses Urdu script, but the user wrote in English letters, "
                        "so reply in Roman Urdu or English only")
    if lang == "ur" and roman_words < 4:
        problems.append("it is in English, but the user wrote Roman Urdu, so write the "
                        "whole answer in Roman Urdu (keep ingredient names and amounts "
                        "in English)")
    if lang == "en" and roman_words >= 6:
        problems.append("it is in Roman Urdu, but the user wrote English, so write the "
                        "whole answer in English")
    if BANNED.search(text):
        problems.append("it mentions pork or alcohol")
    if any(not from_sources(text, m, sources) for m in SUBSTITUTE.finditer(text)):
        problems.append("it suggests a substitute ingredient")
    return problems


def wait_seconds(error: Exception) -> float | None:
    match = RETRY_AFTER.search(str(error))
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds)


def limit_message(error: Exception, lang: str = "en") -> str:
    t = TEXT[lang]
    wait = wait_seconds(error)
    if wait is None:
        when = t["soon"]
    elif wait < 90:
        when = t["seconds"].format(n=math.ceil(wait))
    elif wait < 5400:
        when = t["minutes"].format(n=math.ceil(wait / 60))
    else:
        when = t["hours"].format(n=math.ceil(wait / 3600))
    kind = t["daily"] if is_daily(error) else t["minute"]
    return t["limit"].format(kind=kind, when=when)


_blocked_until: dict[str, float] = {}


def is_daily(error: Exception) -> bool:
    text = str(error)
    return "per day" in text or "(TPD)" in text or "(RPD)" in text


def ready_models() -> list[str]:
    now = time.time()
    return [m for m in MODEL_ORDER if _blocked_until.get(m, 0) <= now]


async def choose_models(client) -> None:
    try:
        ids = {m.id for m in (await client.models.list()).data}
    except Exception:
        return
    usable = [m for m in MODEL_ORDER if m in ids]
    if usable:
        MODEL_ORDER[:] = usable


def block_model(model: str, seconds: float, reason: str) -> None:
    _blocked_until[model] = time.time() + seconds
    rest = [m for m in ready_models() if m != model]
    nxt = f"switching to {rest[0]}" if rest else "no other model left"
    print(f"  [Groq] {model}: {reason}, {nxt}")


async def ask_model(client, messages, tools, tool_choice="auto"):
    last_error: Exception | None = None
    for model in ready_models():
        extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
        for attempt in range(RATE_LIMIT_RETRIES):
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_completion_tokens=MAX_ANSWER_TOKENS,
                    **extra,
                )
                msg = response.choices[0].message
                if msg.content:
                    msg.content = THINK.sub("", msg.content).strip()
                return msg
            except RateLimitError as e:
                last_error = e
                wait = wait_seconds(e)
                if is_daily(e) or (wait is not None and wait > MAX_RATE_WAIT):
                    block_model(model, wait or 60, "daily limit reached" if is_daily(e) else "busy")
                    break
                if attempt == RATE_LIMIT_RETRIES - 1:
                    block_model(model, wait or 30, "still busy")
                    break
                pause = 3.0 if wait is None else wait + 0.5
                print(f"  [Groq busy, waiting {pause:.0f}s...]")
                await asyncio.sleep(pause)
            except NotFoundError as e:
                last_error = e
                block_model(model, 86400, "not available for this key")
                break
            except BadRequestError as e:
                if "tool_use_failed" not in str(e):
                    raise
                last_error = e
                print(f"  [Groq] {model}: broken tool call, trying again")
                if attempt >= 1:
                    break
    if last_error:
        raise last_error
    raise RuntimeError("No Groq model is available right now. Check GROQ_MODEL in .env.")


async def enforce_rules(client, messages, tools, answer: str, user_text: str,
                        sources: str = "") -> str:
    problems = find_problems(answer, user_text, sources)
    if not problems:
        return answer
    print(f"  [rule check] {'; '.join(problems)}. Asking for a rewrite...")
    retry = messages + [
        {"role": "assistant", "content": answer},
        {
            "role": "user",
            "content": (
                "Your last answer broke the rules because " + " and ".join(problems)
                + ". Rewrite the whole answer fixing this, using only the recipe "
                "data from the tools above. Do not call any tools. Write the answer "
                "as plain text only."
            ),
        },
    ]
    only_language = all(p.startswith(LANGUAGE_PROBLEM) for p in problems)
    try:
        fixed = (await ask_model(client, retry, tools, tool_choice="none")).content or ""
    except BadRequestError:
        print("  [rule check] rewrite failed")
        return answer if only_language else TEXT[detect_lang(user_text)]["rule_fail"]
    still = find_problems(fixed, user_text, sources)
    if still and all(p.startswith(LANGUAGE_PROBLEM) for p in still):
        print("  [rule check] language still mixed, keeping the rewrite")
        return fixed
    if still:
        print(f"  [rule check] rewrite still wrong: {'; '.join(still)}")
        return TEXT[detect_lang(user_text)]["rule_fail"]
    return fixed

def drop_unverified_alternatives(answer: str, recipes: list) -> str:
    names = {name.lower() for name, _ in recipes}
    lines = answer.splitlines()
    for i, line in enumerate(lines):
        if not ALTERNATIVE.search(line):
            continue
        following = next((l for l in lines[i + 1:] if l.strip()), "")
        if any(n in (line + " " + following).lower() for n in names):
            continue
        return "\n".join(lines[:i]).rstrip()
    return answer


def strip_ingredient_sections(answer: str) -> str:
    kept = []
    skipping = False
    for line in answer.splitlines():
        if SECTION_HEADING.search(line):
            skipping = True
            continue
        if skipping and (not line.strip() or SECTION_FILLER.search(line)):
            continue
        skipping = False
        kept.append(line)
    return "\n".join(kept).strip()


def parse_check(text: str) -> dict:
    fields = {}
    for line in text.splitlines():
        key, _, value = line.strip().partition(": ")
        fields[key] = value.strip()
    return {
        "uses": USES_ITEM.findall(fields.get("Uses user's", "")),
        "not_in": [x.strip() for x in fields.get("User's items NOT in this recipe", "").split(",")
                   if x.strip() and x.strip() != "none"],
        "missing": [x.strip() for x in fields.get("MISSING, user must buy", "").split(",")
                    if x.strip() and x.strip() != "nothing"],
    }


def ingredient_sections(check: dict, lang: str = "en") -> str:
    t = TEXT[lang]
    lines = [t["uses"]]
    lines += [f"- {mine.strip()} ({t['in_recipe']}: {theirs})" for mine, theirs in check["uses"]] or [t["none"]]
    lines += ["", t["not_in"]]
    lines += [f"- {item}" for item in check["not_in"]] or [t["none"]]
    lines += ["", t["missing"]]
    lines += [f"- {item}" for item in check["missing"]] or [t["nothing"]]
    lines += ["", t["verified"]]
    return "\n".join(lines)


def insert_sections(answer: str, sections: str) -> str:
    lines = answer.splitlines()
    for i, line in enumerate(lines):
        if DISH_LINE.search(line):
            return "\n".join(lines[:i + 1] + ["", sections, ""] + lines[i + 1:])
    return "\n".join(lines[:1] + ["", sections, ""] + lines[1:])


def recipe_blocks(by_text: str) -> list[tuple[str, str]]:
    return [(name, f"- {name} (id: {mid})\n{body}") for name, mid, body in RECIPE_BLOCK.findall(by_text)]


def closest_answer(state: ChatState, blocks: list[tuple[str, str]]) -> str:
    t = TEXT[state.lang]
    lines = [t["only_none"].format(ings=state.user_ingredients), t["no_invent"], "", t["closest"]]
    for name, block in blocks[:2]:
        lines += ["", f"**{name}**", ingredient_sections(parse_check(block), state.lang)]
    lines += ["", t["ask_any"]]
    return "\n".join(lines)


def code_answer(state: ChatState, by_text: str, count: int = 1) -> str:
    t = TEXT[state.lang]
    blocks = recipe_blocks(by_text)
    if not blocks:
        return t["no_recipe"].format(ings=state.user_ingredients)
    if "EXACT MATCH NOT FOUND" in by_text:
        return closest_answer(state, blocks)
    if count > 1 and len(blocks) > 1:
        lines = [t["many_title"].format(n=min(count, len(blocks)), ings=state.user_ingredients)]
        for number, (name, block) in enumerate(blocks[:count], 1):
            lines += ["", f"### {number}. {name}", ingredient_sections(parse_check(block), state.lang)]
        lines += ["", t["many_ask"].format(name=blocks[0][0])]
        return "\n".join(lines)
    name, block = blocks[0]
    lines = [f"**Dish name:** {name}", "", ingredient_sections(parse_check(block), state.lang), "",
             t["one_ask"].format(name=name)]
    return "\n".join(lines)


async def verified_check(session, state: ChatState, recipes: list, answer: str) -> str:
    if not state.user_ingredients or not recipes:
        return answer
    lowered = answer.lower()
    known = list(dict.fromkeys(recipes))
    mentioned = sorted(
        ((lowered.find(name.lower()), name, mid) for name, mid in known if name.lower() in lowered),
        key=lambda m: m[0],
    )

    checks = []
    for _, name, mid in mentioned:
        result = await session.call_tool(
            "check_recipe", {"meal_id": mid, "ingredients": state.user_ingredients}
        )
        checks.append(tool_text(result))

    not_makeable = [c for c in checks if "ONLY the user's items: NO" in c]
    if state.only_available and not_makeable:
        blocks = [block for check in not_makeable for block in recipe_blocks(check + "\n")]
        return closest_answer(state, blocks)
    if not checks:
        return answer
    return insert_sections(answer, ingredient_sections(parse_check(checks[0]), state.lang))


STEPS = re.compile(r"^\s*(\*\*)?\s*(\d+[.)]|step\s*\d+)", re.IGNORECASE | re.MULTILINE)


def enforce_exact_match(answer: str, not_found: list, related: list, lang: str = "en") -> str:
    if not not_found:
        return answer
    t = TEXT[lang]
    dish = not_found[-1]
    names = [name for name, _ in dict.fromkeys(related)]
    if STEPS.search(answer):
        lines = [t["not_found"].format(dish=dish), t["not_other"]]
        if names:
            lines.append(t["related"].format(names=", ".join(names)))
            lines.append(t["related_ask"])
        return "\n".join(lines)
    if dish.lower() not in answer.lower():
        answer = t["not_found"].format(dish=dish) + "\n\n" + answer
    return answer


async def run_turn(client, session, tools, state: ChatState, user_text: str) -> str:
    shrink_history(state)
    state.history.append({"role": "user", "content": user_text})
    state.lang = detect_lang(user_text)
    if FORBIDDEN_REQUEST.search(user_text):
        answer = TEXT[state.lang]["halal_only"]
        state.history.append({"role": "assistant", "content": answer})
        return answer
    if OFF_TOPIC.search(user_text) and not FOOD_HINT.search(user_text):
        answer = TEXT[state.lang]["off_topic"]
        state.history.append({"role": "assistant", "content": answer})
        return answer
    if RELAX.search(user_text):
        state.only_available = False
    elif ONLY_AVAILABLE.search(user_text):
        state.only_available = True
    elif NEW_REQUEST.search(user_text):
        state.only_available = False
    recipes: list = []
    turn_ingredients: list = []
    not_found: list = []
    related: list = []
    related_ids: set = set()
    full_recipe_ids: set = set()
    searched = False
    by_text = ""
    sources: list = []

    for _ in range(MAX_TOOL_ROUNDS):
        messages = [system_message(state), *state.history]
        msg = await ask_model(client, messages, tools)

        if not msg.tool_calls:
            if turn_ingredients:
                state.user_ingredients = ", ".join(dict.fromkeys(turn_ingredients))
            answer = await enforce_rules(
                client, messages, tools, msg.content or "", user_text, "\n".join(sources)
            )
            answer = drop_unverified_alternatives(answer, recipes)
            answer = enforce_exact_match(answer, not_found, related, state.lang)
            if searched:
                mentions_recipe = any(n.lower() in answer.lower() for n, _ in recipes)
                wants_many = bool(WANTS_MANY.search(user_text))
                if (state.only_available and "EXACT MATCH NOT FOUND" in by_text) \
                        or not mentions_recipe or wants_many:
                    answer = code_answer(state, by_text, 3 if wants_many else 1)
                else:
                    answer = await verified_check(
                        session, state, recipes, strip_ingredient_sections(answer)
                    )
            final = MEAL_ID.sub("", answer)
            state.history.append({"role": "assistant", "content": final})
            return final

        state.history.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            name = tc.function.name
            meal_id = str(args.get("meal_id", ""))
            note = ""
            if name == "search_recipe" and args.get("name") and INGREDIENT_REQUEST.search(user_text) \
                    and not DISH_REQUEST.search(user_text):
                query = args["name"]
                name = "by_ingredient"
                args = {"ingredients": ingredient_list(query)}
                print(f"  [switch] user listed ingredients, so '{query}' is searched by ingredients")
                note = (f"The user listed ingredients, so the system ran by_ingredient for "
                        f"'{query}' instead of search_recipe:\n")
            if name == "by_ingredient":
                searched = True
                args["only_available"] = state.only_available
                if args.get("ingredients"):
                    turn_ingredients += [
                        i.strip().lower() for i in args["ingredients"].split(",") if i.strip()
                    ]
            print(f"  [tool] {name}({args})")

            if name == "recipe_details" and meal_id in related_ids:
                print(f"  [blocked] {meal_id} is a different dish from the one requested")
                text = ("BLOCKED: this meal is a DIFFERENT dish from the one the user asked "
                        "for. Do not present its recipe. Tell the user the requested dish "
                        "was not found and offer this dish only by name.")
            elif name == "recipe_details" and meal_id in full_recipe_ids:
                text = "This full recipe was already returned above. Use that."
            else:
                text = tool_text(await session.call_tool(name, args))

            sources.append(text)
            if "API error" in text:
                print(f"  [tool error] {text.splitlines()[0]}")
            if name == "by_ingredient":
                by_text = text
            if name == "search_recipe" and text.startswith("EXACT DISH NOT FOUND"):
                not_found += NOT_FOUND.findall(text)
                found_related = LISTED_RECIPE.findall(text)
                related += found_related
                related_ids |= {mid for _, mid in found_related}
            full_recipe_ids.update(mid for _, mid in RECIPE_ID.findall(text))
            recipes += RECIPE_ID.findall(text) + LISTED_RECIPE.findall(text)
            for line in text.splitlines():
                if line.startswith("Other matches"):
                    recipes += OTHER_MATCH.findall(line)
            state.history.append({"role": "tool", "tool_call_id": tc.id, "content": note + text})

    state.history.append({"role": "assistant", "content": "I couldn't finish that request."})
    return TEXT[state.lang]["unfinished"]


async def main():
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Missing GROQ_API_KEY. Create a .env file and add your free key.")

    client = AsyncGroq()
    await choose_models(client)
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            tools = mcp_tools_to_groq(mcp_tools)

            print("AI Kitchen Assistant (Groq + MCP)")
            print(f"Tools: {[t.name for t in mcp_tools]}")
            print(f"Models (in order): {' -> '.join(MODEL_ORDER)}")
            print("Ask me what to cook, or about nutrition. Type 'exit' to quit.\n")

            state = ChatState()
            while True:
                user_text = input("You: ").strip()
                if user_text.lower() in {"exit", "quit"}:
                    break
                if not user_text:
                    continue
                saved = list(state.history)
                try:
                    answer = await run_turn(client, session, tools, state, user_text)
                except RateLimitError as e:
                    state.history = saved
                    print(f"  [Groq limit] {str(e).splitlines()[0][:200]}")
                    answer = limit_message(e, detect_lang(user_text))
                except Exception as e:
                    state.history = saved
                    answer = f"Error: {e}"
                print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    asyncio.run(main())