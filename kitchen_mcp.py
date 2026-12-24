import asyncio
import re
import sys

import httpx

try:
    from mcp.server.mcpserver import MCPServer as Server
    MCP_V2 = True
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server
    MCP_V2 = False

MEALDB = "https://www.themealdb.com/api/json/v1/1"
OFF = "https://world.openfoodfacts.org"
OFF_SEARCH = "https://search.openfoodfacts.org/search"
HEADERS = {"User-Agent": "KitchenAssistant/1.0 (student project)"}
NUTRITION_FIELDS = "code,product_name,brands,nutriscore_grade,nutriments"
MAX_LOOKUPS = 120
CONCURRENCY = 8
RETRY_STATUS = {429, 500, 502, 503, 504}

NOT_ALLOWED = {
    "pork", "bacon", "ham", "chorizo", "prosciutto", "pancetta", "lard",
    "salami", "pepperoni", "wine", "beer", "brandy", "rum", "sherry",
    "sake", "bourbon", "whisky", "whiskey", "vodka", "cider",
}

MODIFIERS = {
    "double", "single", "heavy", "light", "whipping", "whipped", "thick",
    "fresh", "frozen", "large", "medium", "small", "free", "range", "organic",
    "whole", "full", "fat", "low", "plain", "ripe", "sliced", "slice",
    "chopped", "diced", "minced", "grated", "beaten", "boneless", "skinless",
    "white", "brown", "stale", "dried", "ground", "raw", "cooked", "unsalted",
    "salted", "yolk", "breast", "thigh", "leg", "wing", "drumstick",
    "basmati", "jasmine", "long", "grain", "red", "green", "powder",
}

BASIC_ITEMS = {"salt", "water", "oil"}
BASIC_WORDS = {
    "vegetable", "sunflower", "cooking", "canola", "rapeseed", "frying",
    "sea", "table", "fine", "cold", "hot", "warm", "boiling",
}

mcp = Server("kitchen-assistant")
_ingredient_names: list[str] = []


async def _get(url: str, params: dict | None = None, tries: int = 3) -> dict:
    last_error: Exception | None = None
    async with httpx.AsyncClient(timeout=30, headers=HEADERS, follow_redirects=True) as client:
        for attempt in range(tries):
            try:
                resp = await client.get(url, params=params)
                if resp.status_code in RETRY_STATUS:
                    raise httpx.HTTPStatusError(
                        f"Server busy ({resp.status_code})", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, ValueError) as e:
                last_error = e
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code not in RETRY_STATUS:
                    break
                await asyncio.sleep(1.5 * (attempt + 1))
    raise httpx.HTTPError(str(last_error))


def _meals(data: dict) -> list[dict]:
    meals = data.get("meals")
    return meals if isinstance(meals, list) else []


def _norm(word: str) -> str:
    if word.endswith("oes") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _words(text: str) -> set[str]:
    return {_norm(w) for w in re.findall(r"[a-z]+", text.lower())}


def _same(user_item: str, recipe_item: str) -> bool:
    user_words = _words(user_item)
    recipe_words = _words(recipe_item)
    if not user_words or not recipe_words:
        return False
    if user_words <= recipe_words:
        return (recipe_words - user_words) <= MODIFIERS
    if recipe_words <= user_words:
        return (user_words - recipe_words) <= MODIFIERS
    return False


def _is_basic(item: str) -> bool:
    words = _words(item)
    return bool(words & BASIC_ITEMS) and words <= BASIC_ITEMS | BASIC_WORDS


def _recipe_ingredients(meal: dict) -> list[str]:
    return [
        (meal.get(f"strIngredient{i}") or "").strip()
        for i in range(1, 21)
        if (meal.get(f"strIngredient{i}") or "").strip()
    ]


def _blocked(meal: dict) -> list[str]:
    found = []
    for ing in _recipe_ingredients(meal):
        if "vinegar" in ing.lower():
            continue
        if _words(ing) & NOT_ALLOWED:
            found.append(ing)
    return found


def _blocked_name(dish_name: str) -> bool:
    return bool(_words(dish_name) & NOT_ALLOWED)


def _check(meal: dict, wanted: list[str]) -> dict:
    ings = _recipe_ingredients(meal)
    found, used = {}, set()
    for want in wanted:
        for ing in ings:
            if _same(want, ing):
                found[want] = ing
                used.add(ing)
                break
    missing = []
    for ing in ings:
        if ing in used or _is_basic(ing) or ing.lower() in {m.lower() for m in missing}:
            continue
        missing.append(ing)
    return {
        "found": found,
        "not_in_recipe": [w for w in wanted if w not in found],
        "missing": missing,
    }


def _format_check(meal: dict, check: dict) -> str:
    uses = ", ".join(f"{w} (listed as '{ing}')" for w, ing in check["found"].items())
    return "\n".join([
        f"- {meal['strMeal']} (id: {meal['idMeal']})",
        f"  Uses user's: {uses or 'none'}",
        f"  User's items NOT in this recipe: {', '.join(check['not_in_recipe']) or 'none'}",
        f"  MISSING, user must buy: {', '.join(check['missing']) or 'nothing'}",
        f"  Can be made with ONLY the user's items: {'YES' if not check['missing'] else 'NO'}",
    ])


def _format_meal(meal: dict) -> str:
    ingredients = []
    for i in range(1, 21):
        name = (meal.get(f"strIngredient{i}") or "").strip()
        measure = (meal.get(f"strMeasure{i}") or "").strip()
        if name:
            ingredients.append(f"- {name}: {measure}" if measure else f"- {name}")
    lines = [
        f"Name: {meal.get('strMeal')}",
        f"ID: {meal.get('idMeal')}",
        f"Category: {meal.get('strCategory')} | Cuisine: {meal.get('strArea')}",
        "Ingredients:",
        *ingredients,
        "Instructions:",
        (meal.get("strInstructions") or "").strip(),
    ]
    if meal.get("strYoutube"):
        lines.append(f"Video: {meal['strYoutube']}")
    return "\n".join(lines)


def _format_product(p: dict) -> str:
    n = p.get("nutriments") or {}

    def val(key, unit="g"):
        v = n.get(f"{key}_100g")
        return f"{round(v, 1)} {unit}" if isinstance(v, (int, float)) else "n/a"

    grade = (p.get("nutriscore_grade") or "n/a").upper()
    brands = p.get("brands")
    if isinstance(brands, list):
        brands = ", ".join(brands)
    return "\n".join([
        f"Product: {p.get('product_name') or 'Unknown'} ({brands or 'no brand'})",
        f"Barcode: {p.get('code', 'n/a')} | Nutri-Score: {grade}",
        "Per 100 g:",
        f"- Energy: {val('energy-kcal', 'kcal')}",
        f"- Fat: {val('fat')} | Saturated fat: {val('saturated-fat')}",
        f"- Carbs: {val('carbohydrates')} | Sugars: {val('sugars')}",
        f"- Protein: {val('proteins')} | Salt: {val('salt')}",
    ])


async def _all_ingredient_names() -> list[str]:
    global _ingredient_names
    if not _ingredient_names:
        data = await _get(f"{MEALDB}/list.php", {"i": "list"})
        _ingredient_names = [m["strIngredient"] for m in _meals(data) if m.get("strIngredient")]
    return _ingredient_names


async def _lookup(meal_id: str, sem: asyncio.Semaphore) -> dict | None:
    async with sem:
        meals = _meals(await _get(f"{MEALDB}/lookup.php", {"i": meal_id}))
        return meals[0] if meals else None


async def _filter(variant: str, sem: asyncio.Semaphore) -> list[dict]:
    async with sem:
        return _meals(await _get(f"{MEALDB}/filter.php", {"i": variant.replace(" ", "_")}))


def _other_matches(meals: list[dict]) -> str:
    if not meals:
        return ""
    names = ", ".join(f"{m['strMeal']} (id: {m['idMeal']})" for m in meals[:4])
    return f"\n\nOther matches (use recipe_details for full recipe): {names}"


URDU_TO_ENGLISH = {
    "aloo": "potatoes", "alu": "potatoes", "aaloo": "potatoes",
    "anda": "egg", "anday": "egg", "ande": "egg", "andey": "egg",
    "pyaz": "onion", "piyaz": "onion", "payaz": "onion",
    "tamatar": "tomato", "tamater": "tomato",
    "chawal": "rice", "chaawal": "rice",
    "murgh": "chicken", "murghi": "chicken", "murgi": "chicken",
    "doodh": "milk", "dudh": "milk",
    "dahi": "yogurt", "dahee": "yogurt",
    "makhan": "butter", "makkhan": "butter",
    "cheeni": "sugar", "chini": "sugar",
    "namak": "salt",
    "lehsan": "garlic", "lahsan": "garlic", "lehson": "garlic",
    "adrak": "ginger",
    "gobi": "cauliflower", "phool gobi": "cauliflower", "band gobi": "cabbage",
    "palak": "spinach",
    "bhindi": "okra",
    "matar": "peas", "mattar": "peas",
    "dal": "lentils", "daal": "lentils",
    "chana": "chickpeas", "chanay": "chickpeas", "chane": "chickpeas",
    "aata": "flour", "atta": "flour", "maida": "flour",
    "hari mirch": "green chilli", "lal mirch": "chilli powder",
    "lal mirch powder": "chilli powder", "pisi lal mirch": "chilli powder",
    "kali mirch": "black pepper", "garam masala": "garam masala",
    "dhaniya": "coriander", "dhania": "coriander",
    "zeera": "cumin", "zira": "cumin", "jeera": "cumin",
    "haldi": "turmeric",
    "kheera": "cucumber", "khira": "cucumber",
    "gajar": "carrots", "gajjar": "carrots",
    "baingan": "aubergine", "bengan": "aubergine",
    "shimla mirch": "pepper",
    "kela": "banana", "kelay": "banana",
    "aam": "mango", "seb": "apple",
    "macroni": "macaroni", "makroni": "macaroni",
    "qeema": "minced beef", "keema": "minced beef",
}


def _english(item: str) -> str:
    item = item.strip().lower()
    return URDU_TO_ENGLISH.get(item, item)


def _split(ingredients: str) -> list[str]:
    return list(dict.fromkeys(_english(i) for i in ingredients.split(",") if i.strip()))


@mcp.tool()
async def search_recipe(name: str) -> str:
    """Search recipes by dish name, e.g. "biryani", "pasta", "chicken curry".
    Returns full recipes whose names contain the requested name. If none exist,
    returns only the names and ids of related (different) dishes.

    Args:
        name: Dish name or part of it.
    """
    try:
        meals = [m for m in _meals(await _get(f"{MEALDB}/search.php", {"s": name})) if not _blocked(m)]
        if meals:
            return _format_meal(meals[0]) + _other_matches(meals[1:])

        word_hits = []
        for word in {w.lower() for w in re.findall(r"[a-zA-Z]+", name) if len(w) > 2}:
            found = [m for m in _meals(await _get(f"{MEALDB}/search.php", {"s": word})) if not _blocked(m)]
            if found:
                word_hits.append(found)
    except httpx.HTTPError as e:
        return f"Recipe API error: {e}"

    word_hits.sort(key=len)
    related: dict[str, dict] = {}
    for found in word_hits:
        for meal in found:
            related.setdefault(meal["idMeal"], meal)

    if not related:
        return f"No dish found matching '{name}'."
    lines = [
        f"EXACT DISH NOT FOUND: TheMealDB has no recipe named '{name}'.",
        "Related dishes (these are DIFFERENT dishes; do not present their recipes "
        "unless the user asks for one by name):",
    ]
    lines += [f"- {m['strMeal']} (id: {m['idMeal']})" for m in list(related.values())[:3]]
    return "\n".join(lines)


@mcp.tool()
async def by_ingredient(ingredients: str, only_available: bool = False) -> str:
    """Find recipes for the user's ingredients. Searches every name variant of each
    ingredient (e.g. cream -> Double Cream, Heavy Cream), checks each candidate
    recipe's full ingredient list, and reports which user ingredients it really
    uses and exactly which ingredients the user would still need to buy.

    Args:
        ingredients: Comma-separated list of what the user has, in English if
            possible, e.g. "mango, cream". Common Urdu names like "aloo" or
            "anday" are translated automatically.
        only_available: True if the user wants to cook ONLY with these items
            (plus salt, water and cooking oil). Then only recipes with nothing
            missing are returned.
    """
    wanted = _split(ingredients)
    if not wanted:
        return "Please provide at least one ingredient."

    sem = asyncio.Semaphore(CONCURRENCY)
    try:
        try:
            names = await _all_ingredient_names()
        except httpx.HTTPError:
            names = []
        pairs = []
        for want in wanted:
            variants = {n for n in names if _same(want, n)} | {want}
            pairs += [(want, v) for v in variants]
        filtered = await asyncio.gather(*(_filter(v, sem) for _, v in pairs))
    except httpx.HTTPError as e:
        return f"Recipe API error: {e}"

    hits: dict[str, set[str]] = {}
    for (want, _), meals in zip(pairs, filtered):
        for meal in meals:
            if not _blocked_name(meal["strMeal"]):
                hits.setdefault(meal["idMeal"], set()).add(want)
    if not hits:
        return (f"No recipes found that use: {', '.join(wanted)}. "
                "Try a more common ingredient like chicken, egg or rice.")

    candidates = sorted(hits, key=lambda mid: -len(hits[mid]))
    to_check = candidates[:MAX_LOOKUPS]
    details = await asyncio.gather(*(_lookup(mid, sem) for mid in to_check), return_exceptions=True)

    results = []
    for meal in details:
        if not isinstance(meal, dict) or _blocked(meal):
            continue
        check = _check(meal, wanted)
        if check["found"]:
            results.append((meal, check))
    if not results:
        return f"No suitable recipes found that use: {', '.join(wanted)}."

    results.sort(key=lambda r: (-len(r[1]["found"]), len(r[1]["missing"])))

    if only_available:
        exact = [r for r in results if not r[1]["missing"]]
        if not exact:
            lines = [
                f"EXACT MATCH NOT FOUND: no recipe in TheMealDB can be made with ONLY "
                f"{', '.join(wanted)} (plus salt, water and cooking oil).",
                f"Checked {len(to_check)} of {len(candidates)} candidate recipes.",
                "Closest recipes (NOT makeable, they need extra items):",
            ]
            for meal, check in results[:3]:
                lines += ["", _format_check(meal, check)]
            return "\n".join(lines)
        results = exact

    lines = [
        f"User has: {', '.join(wanted)}",
        f"Checked {len(to_check)} of {len(candidates)} candidate recipes. Best first:",
    ]
    for meal, check in results[:3]:
        lines += ["", _format_check(meal, check)]
    lines += ["", "Use recipe_details with an id for the full recipe."]
    return "\n".join(lines)


@mcp.tool()
async def check_recipe(meal_id: str, ingredients: str) -> str:
    """Verify one recipe against the user's ingredients. Returns which of the
    user's ingredients the recipe really uses and exactly what must be bought.

    Args:
        meal_id: Meal id, e.g. "52772".
        ingredients: Comma-separated list of what the user has, e.g. "mango, cream".
    """
    try:
        meals = _meals(await _get(f"{MEALDB}/lookup.php", {"i": meal_id}))
    except httpx.HTTPError as e:
        return f"Recipe API error: {e}"
    if not meals:
        return f"No recipe found with id {meal_id}."
    if _blocked(meals[0]):
        return f"{meals[0]['strMeal']} is not suitable."
    return _format_check(meals[0], _check(meals[0], _split(ingredients)))


@mcp.tool()
async def recipe_details(meal_id: str) -> str:
    """Get the full recipe (ingredients, measurements, steps, video) by meal id.

    Args:
        meal_id: Meal id from by_ingredient or search_recipe, e.g. "52772".
    """
    try:
        meals = _meals(await _get(f"{MEALDB}/lookup.php", {"i": meal_id}))
    except httpx.HTTPError as e:
        return f"Recipe API error: {e}"
    if not meals:
        return f"No recipe found with id {meal_id}."
    blocked = _blocked(meals[0])
    if blocked:
        return (f"{meals[0]['strMeal']} contains {', '.join(blocked)}, so it is not "
                "suitable. Choose a different recipe.")
    return _format_meal(meals[0])


@mcp.tool()
async def random_recipe() -> str:
    """Get one random recipe for inspiration."""
    for _ in range(5):
        try:
            meals = _meals(await _get(f"{MEALDB}/random.php"))
        except httpx.HTTPError as e:
            return f"Recipe API error: {e}"
        if meals and not _blocked(meals[0]):
            return _format_meal(meals[0])
    return "Couldn't find a suitable random recipe. Please try again."


async def _nutrition_legacy(product: str) -> list[dict]:
    params = {
        "search_terms": product,
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": 3,
        "fields": NUTRITION_FIELDS,
    }
    data = await _get(f"{OFF}/cgi/search.pl", params, tries=2)
    return [p for p in data.get("products") or [] if p.get("nutriments")]


async def _nutrition_new(product: str) -> list[dict]:
    params = {"q": product, "page_size": 3, "fields": NUTRITION_FIELDS}
    data = await _get(OFF_SEARCH, params, tries=2)
    return [p for p in data.get("hits") or [] if p.get("nutriments")]


@mcp.tool()
async def get_nutrition(product: str) -> str:
    """Get nutrition facts (calories, sugar, fat, protein) for a food product.

    Args:
        product: Product or food name, e.g. "nutella", "basmati rice", "oats".
    """
    errors = []
    for search in (_nutrition_legacy, _nutrition_new):
        try:
            products = await search(product)
        except httpx.HTTPError as e:
            errors.append(str(e))
            continue
        if products:
            return "\n\n".join(_format_product(p) for p in products[:3])
    if errors and len(errors) == 2:
        return f"Nutrition API error: Open Food Facts is not responding ({errors[-1]})."
    return f"No nutrition data found for '{product}'."


@mcp.tool()
async def nutrition_by_barcode(barcode: str) -> str:
    """Get nutrition facts for a packaged product using its barcode.

    Args:
        barcode: Product barcode, e.g. "3017620422003" (Nutella).
    """
    try:
        data = await _get(f"{OFF}/api/v2/product/{barcode}.json", {"fields": NUTRITION_FIELDS})
    except httpx.HTTPError as e:
        return f"Nutrition API error: {e}"
    if data.get("status") != 1 or not data.get("product"):
        return f"No product found with barcode {barcode}."
    return _format_product(data["product"])


if __name__ == "__main__":
    if "--http" in sys.argv:
        if MCP_V2:
            mcp.run("sse", host="0.0.0.0", port=8000)
        else:
            mcp.settings.host, mcp.settings.port = "0.0.0.0", 8000
            mcp.run("sse")
    else:
        mcp.run("stdio")