"""Example usage of a remote MCP server (Floo) with streamable_http transport

- config: configs/agents/examples/mcp/floo_example.yaml
- env: FLOO_KEY (your Floo API key, sent as a Bearer token)

Floo (https://getfloo.com) is a platform for building and running production
web apps with your agent: hosting, Postgres, auth, scheduled jobs and storage,
managed through MCP. Its MCP server is hosted, so there is no local server.py
to run first, unlike the other examples in this directory.

Usage:
    export FLOO_KEY=<your Floo API key>
    python examples/mcp/floo_example/main.py
"""

import asyncio

from utu.agents import SimpleAgent


async def main():
    queries = (
        "List the apps in my Floo account.",
        "Create a new Floo app called 'hello-floo' and tell me its URL.",
    )

    async with SimpleAgent(config="examples/mcp/floo_example.yaml") as agent:
        for query in queries:
            await agent.chat_streamed(query)


if __name__ == "__main__":
    asyncio.run(main())
