Most AI chatbots tend to guess recipes or invent ingredients when they don't know the answer. To prevent that, I designed ChefBot around a custom Model Context Protocol (MCP) server and a multi-agent workflow so every recipe and nutrition figure comes straight from real APIs and gets verified by Python code before reaching the user.
Here is how it comes together:
7-Tool MCP Server: Connects directly to TheMealDB and Open Food Facts to pull live recipes, cooking steps, dish photos, and per-100g nutrition details via product name or barcode.
Three-Agent Pipeline: A manager agent handles user queries and memory, Groq AI chooses the right MCP tools and drafts replies (with automatic model fallback), and a rule-checker agent validates every response.
Practical Kitchen Modes: Users can search by what is already in their kitchen—including an "only these items" mode that lists matched vs. missing ingredients without making anything up.
English & Roman Urdu Support: Detects the user's language, translates Urdu food terms, and replies naturally in the same language.
Built-in Guardrails: Filters out pork and alcohol for Halal compliance, keeps conversations focused on cooking, and serves everything through a FastAPI web dashboard with an animated robot chef.   
Building this gave me solid hands-on practice with MCP tool design, multi-agent coordination, and adding deterministic code checks on top of LLM outputs.
Tech Stack: Python • FastAPI • MCP • Groq API • TheMealDB API • Open Food Facts API • HTML/CSS/JS
#AgenticAI #ModelContextProtocol #MCP #AIAgents #Python #FastAPI #Groq #AgentBasedModeling #LLM #ArtificialIntelligence #FullStackAI #BilingualSupport
