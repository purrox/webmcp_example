"""CrewAI agent that books appointments through a webMCP-enabled page via Chrome DevTools MCP.

webMCP is experimental: no Chrome MCP extension bridges tools registered via
`navigator.modelContext` through to MCP clients as first-class tools yet. But
Chrome (146+, with the "WebMCP for testing" flag enabled) exposes a testing
surface — `navigator.modelContextTesting` — that lets any code on the page list
and execute registered tools. We use that surface directly, reaching it
through `chrome-devtools-mcp`'s `evaluate_script` tool.

When an extension lands that bridges webMCP tools directly, the evaluate_script
indirection collapses — the agent just calls `bookAppointment` as a native MCP
tool.
"""
import os
import shutil
import sys
from datetime import date, timedelta
from urllib.error import URLError
from urllib.request import Request, urlopen

from crewai import Agent, Crew, Task
from crewai_tools import MCPServerAdapter
from dotenv import load_dotenv
from mcp import StdioServerParameters

PAGE_URL_HINT = "appointments.html"


def preflight_chrome(debug_url: str) -> None:
    """Fail fast if Chrome isn't running with remote debugging enabled."""
    probe = debug_url.rstrip("/") + "/json/version"
    try:
        urlopen(Request(probe, method="GET"), timeout=2)
    except URLError as e:
        reason = str(getattr(e, "reason", e)).lower()
        if "refused" in reason or "timed out" in reason:
            print(
                f"\nCannot reach Chrome DevTools at {debug_url}.\n"
                "Start Chrome with remote debugging enabled first:\n\n"
                '  Windows:  "%ProgramFiles%\\Google\\Chrome\\Application\\chrome.exe" '
                "--remote-debugging-port=9222 --user-data-dir=\"%TEMP%\\chrome-webmcp\"\n"
                '  macOS:    /Applications/Google\\ Chrome.app/Contents/MacOS/Google\\ Chrome '
                "--remote-debugging-port=9222 --user-data-dir=/tmp/chrome-webmcp\n"
                "  Linux:    google-chrome --remote-debugging-port=9222 "
                "--user-data-dir=/tmp/chrome-webmcp\n\n"
                "Then enable the webMCP flag at chrome://flags once, and open the "
                "booking page at http://localhost:8000/appointments.html.\n",
                file=sys.stderr,
            )
            sys.exit(1)
    except Exception:
        # Any response at all means Chrome is there; let the adapter proceed.
        pass


def build_backstory() -> str:
    today = date.today().isoformat()
    next_week = (date.today() + timedelta(days=7)).isoformat()
    return f"""You book appointments on a web page that declares its capabilities via
webMCP (navigator.modelContext). Chrome exposes a testing surface,
`navigator.modelContextTesting`, that lets you list and execute the tools the
page has registered. You reach it by evaluating small JavaScript snippets in
the booking tab through chrome-devtools-mcp.

Environment
- chrome-devtools-mcp is connected. Relevant tools in your tool list:
  * `list_pages` — enumerate open tabs.
  * `select_page` — switch to a page by index or id so subsequent calls apply
    to it.
  * `evaluate_script` — run a JavaScript function expression in the currently
    selected page and return its value.
  (Other tools exist — navigate, click, screenshot — you don't need them.)
- A Chrome tab is already open on the booking page (URL contains
  "{PAGE_URL_HINT}"). You do NOT navigate — just find that tab and select it.
- Today's date is {today}. One week from today is {next_week}. Use these when
  the user asks for relative dates like "next Tuesday".

webMCP API you will invoke (via evaluate_script)
- `navigator.modelContextTesting.listTools()` — returns an array of registered
  tools with their names, descriptions, and input schemas. Returns a real
  object, use directly.
- `navigator.modelContextTesting.executeTool(name, inputJsonString)` — invokes
  a registered tool by name.

  IMPORTANT: executeTool takes a JSON STRING as the second argument (not an
  object) and returns a JSON STRING. This is a common gotcha. Always wrap the
  input with JSON.stringify(...) and unwrap the result with JSON.parse(...).

evaluate_script's argument schema
    - function: string — a JavaScript arrow function, as a string.
    - args: array (optional) — do NOT use; inline all values into the function.

Literal examples of evaluate_script tool calls (copy these shapes exactly)

  Listing tools (no JSON.stringify needed — listTools returns object):
    {{
      "function": "async () => await navigator.modelContextTesting.listTools()"
    }}

  Listing slots for a day (JSON.stringify input, JSON.parse result):
    {{
      "function": "async () => JSON.parse(await navigator.modelContextTesting.executeTool('listSlots', JSON.stringify({{ date: '{next_week}' }})))"
    }}

  Booking (same pattern):
    {{
      "function": "async () => JSON.parse(await navigator.modelContextTesting.executeTool('bookAppointment', JSON.stringify({{ name: 'Carlos', email: 'carlos.salas@example.com', slot: '{next_week} 15:00', reason: 'haircut' }})))"
    }}

Workflow
1. Call `list_pages`. Pick the tab whose URL contains "{PAGE_URL_HINT}".
2. Call `select_page` with that tab's index or id.
3. Call `evaluate_script` with the listTools snippet above to see available
   tools and their input schemas.
4. Call `evaluate_script` with an executeTool snippet for `listSlots` to find
   an available slot matching the user's request.
5. Call `evaluate_script` with an executeTool snippet for `bookAppointment`
   using a slot that listSlots just returned as available.

Rules
- Never invent a slot. Only book slots that `listSlots` returned as available.
- The `slot` argument to `bookAppointment` must be formatted EXACTLY as
  'YYYY-MM-DD HH:MM' (24-hour clock, space between date and time).
- Report the booking id and exact slot at the end, or a clear explanation if
  nothing matched.
"""


def main() -> None:
    load_dotenv()

    chrome_debug_url = os.environ.get("CHROME_DEBUG_URL", "http://127.0.0.1:9222")
    preflight_chrome(chrome_debug_url)

    npx = shutil.which("npx") or shutil.which("npx.cmd") or "npx"
    server_params = StdioServerParameters(
        command=npx,
        args=[
            "-y",
            "chrome-devtools-mcp@latest",
            "--browser-url",
            chrome_debug_url,
        ],
        env={**os.environ},
    )

    user_request = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Book a 30-min slot next Tuesday at 3pm for Carlos (carlos.salas@example.com), reason: haircut."
    )

    model = os.environ.get("OPENAI_MODEL_NAME", "gpt-4.1-mini")

    with MCPServerAdapter(server_params) as mcp_tools:
        tool_names = [t.name for t in mcp_tools]
        print(f"Connected to chrome-devtools-mcp. Discovered {len(mcp_tools)} tools.")
        print(f"  Tools: {tool_names}")
        print(f"  Model: {model}\n")

        booker = Agent(
            role="Personal appointment booker",
            goal=(
                "Fulfil the user's booking request by calling the webMCP tools "
                "exposed by the booking page, via chrome-devtools-mcp's "
                "evaluate_script."
            ),
            backstory=build_backstory(),
            tools=mcp_tools,
            llm=model,
            verbose=True,
            allow_delegation=False,
        )

        task = Task(
            description=(
                f"User request: {user_request}\n\n"
                "Follow the workflow from your backstory: find the booking tab "
                "with list_pages + select_page, discover webMCP tools with "
                "navigator.modelContextTesting.listTools(), find an available "
                "slot with listSlots, then book it with bookAppointment. "
                "Return the confirmation id and exact slot."
            ),
            expected_output=(
                "A one-line confirmation with the booking id and the exact slot, "
                "or a clear explanation if no slot matched the request."
            ),
            agent=booker,
        )

        result = Crew(agents=[booker], tasks=[task], verbose=True).kickoff()

        print("\n" + "=" * 50)
        print("Result:")
        print("=" * 50)
        print(result)


if __name__ == "__main__":
    main()
