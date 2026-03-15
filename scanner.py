"""
Port Scanner with Claude API Tool Use and LangSmith Tracing.

This tool lets you interact with Claude to scan open ports on a target
using nmap. Claude decides when and how to invoke the nmap scan based
on your natural-language requests.

Usage:
    python scanner.py

Prerequisites:
    - nmap installed on the system (e.g. `sudo apt install nmap`)
    - pip install -r requirements.txt
    - Copy .env.example to .env and fill in your API keys
"""

import json
import os
import shlex
import subprocess

import anthropic
from dotenv import load_dotenv
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

load_dotenv()

# ---------------------------------------------------------------------------
# Anthropic client
# ---------------------------------------------------------------------------
client = anthropic.Anthropic()

MODEL = "claude-sonnet-4-6"

# ---------------------------------------------------------------------------
# Allowed nmap scan types (whitelist for safety)
# ---------------------------------------------------------------------------
ALLOWED_SCAN_TYPES = {
    "tcp_syn": "-sS",
    "tcp_connect": "-sT",
    "udp": "-sU",
    "service_version": "-sV",
    "os_detection": "-O",
    "ping": "-sn",
    "quick": "-T4 -F",
}

# ---------------------------------------------------------------------------
# Tool definition for Claude
# ---------------------------------------------------------------------------
NMAP_TOOL = {
    "name": "run_nmap_scan",
    "description": (
        "Execute an nmap port scan against a target host or IP address. "
        "Use this tool when the user asks to scan ports, check open services, "
        "or perform network reconnaissance on a specific target. "
        "Only use this on targets the user has explicit authorization to scan."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": (
                    "The target host, IP address, or CIDR range to scan. "
                    "Examples: '192.168.1.1', 'scanme.nmap.org', '10.0.0.0/24'"
                ),
            },
            "scan_type": {
                "type": "string",
                "enum": list(ALLOWED_SCAN_TYPES.keys()),
                "description": (
                    "The type of scan to perform. Options: "
                    "tcp_syn (SYN scan, fast & stealthy), "
                    "tcp_connect (full TCP connect), "
                    "udp (UDP scan), "
                    "service_version (detect service versions), "
                    "os_detection (detect OS), "
                    "ping (host discovery only), "
                    "quick (fast scan of common ports)"
                ),
            },
            "ports": {
                "type": "string",
                "description": (
                    "Port specification. Examples: '80', '1-1024', "
                    "'22,80,443', '80,443,8080-8090'. "
                    "Omit for default port selection."
                ),
            },
        },
        "required": ["target", "scan_type"],
    },
}


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------
@traceable(name="nmap_scan_execution", run_type="tool")
def execute_nmap_scan(target: str, scan_type: str, ports: str | None = None) -> str:
    """Run an nmap scan and return the results as a string."""

    if scan_type not in ALLOWED_SCAN_TYPES:
        return json.dumps({"error": f"Unknown scan type: {scan_type}"})

    # Build the nmap command safely
    cmd = ["nmap"]
    cmd.extend(shlex.split(ALLOWED_SCAN_TYPES[scan_type]))

    if ports:
        # Validate port specification (digits, commas, dashes only)
        if not all(c in "0123456789,-" for c in ports):
            return json.dumps({"error": f"Invalid port specification: {ports}"})
        cmd.extend(["-p", ports])

    cmd.append(target)

    print(f"\n[*] Executing: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )

        output = {
            "command": " ".join(cmd),
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.returncode,
        }

        if result.returncode != 0 and result.stderr:
            output["note"] = "Scan completed with errors. You may need root/sudo for some scan types."

        return json.dumps(output)

    except FileNotFoundError:
        return json.dumps({
            "error": "nmap is not installed. Install it with: sudo apt install nmap"
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Scan timed out after 300 seconds."})
    except Exception as e:
        return json.dumps({"error": f"Scan failed: {str(e)}"})


def dispatch_tool(name: str, tool_input: dict) -> str:
    """Dispatch a tool call to the appropriate handler."""
    if name == "run_nmap_scan":
        return execute_nmap_scan(
            target=tool_input["target"],
            scan_type=tool_input["scan_type"],
            ports=tool_input.get("ports"),
        )
    return json.dumps({"error": f"Unknown tool: {name}"})


# ---------------------------------------------------------------------------
# Agentic conversation loop
# ---------------------------------------------------------------------------
@traceable(name="port_scanner_conversation", run_type="chain")
def chat(user_message: str, messages: list) -> list:
    """
    Send a user message to Claude with the nmap tool available.
    Handles the agentic loop: if Claude calls a tool, execute it
    and feed the result back until Claude produces a final answer.
    """
    messages.append({"role": "user", "content": user_message})

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=(
                "You are a cybersecurity assistant that helps with authorized "
                "network scanning and port analysis. You have access to nmap "
                "through the run_nmap_scan tool.\n\n"
                "IMPORTANT RULES:\n"
                "1. Always confirm the user has authorization before scanning.\n"
                "2. Explain what each scan does before running it.\n"
                "3. After the scan, analyze the results and highlight security findings.\n"
                "4. Suggest next steps for further investigation if appropriate.\n"
                "5. Never scan targets without explicit user consent."
            ),
            tools=[NMAP_TOOL],
            messages=messages,
        )

        # Append assistant response to history
        messages.append({"role": "assistant", "content": response.content})

        # If Claude is done (no more tool calls), print and break
        if response.stop_reason == "end_turn":
            for block in response.content:
                if block.type == "text":
                    print(f"\nClaude: {block.text}\n")
            break

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "text":
                print(f"\nClaude: {block.text}")
            elif block.type == "tool_use":
                print(f"\n[Tool Call] {block.name}({json.dumps(block.input, indent=2)})")
                result = dispatch_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

        # Feed tool results back to Claude
        if tool_results:
            messages.append({"role": "user", "content": tool_results})

    return messages


# ---------------------------------------------------------------------------
# Main interactive loop
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Port Scanner - Powered by Claude + Nmap")
    print("  LangSmith Project: nmap-tools")
    print("=" * 60)
    print("\nAsk Claude to scan ports on a target you're authorized to test.")
    print("Examples:")
    print("  - Scan open ports on scanme.nmap.org")
    print("  - Do a quick scan of 192.168.1.1")
    print("  - Check what services are running on 10.0.0.1 ports 80,443")
    print("\nType 'quit' or 'exit' to stop.\n")

    messages = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        messages = chat(user_input, messages)


if __name__ == "__main__":
    main()
