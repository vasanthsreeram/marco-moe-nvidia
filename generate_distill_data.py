"""
Generate SFT distillation data from Step 3.5 Flash via OpenRouter.

Sends prompts to the teacher model and saves (system, prompt, completion) triples
as JSONL for fine-tuning our Gemma3 MoE.

Usage:
  export OPENROUTER_API_KEY=sk-or-...
  python generate_distill_data.py --output data/distill/tool_calling.jsonl --category tool_calling --n 5000
  python generate_distill_data.py --output data/distill/reasoning.jsonl --category reasoning --n 5000
  python generate_distill_data.py --output data/distill/instruction.jsonl --category instruction --n 5000
  python generate_distill_data.py --from-prompts prompts.jsonl --output data/distill/custom.jsonl
"""
import os, sys, json, time, argparse, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import requests
except ImportError:
    print("pip install requests")
    sys.exit(1)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "stepfun/step-3.5-flash"

# ─── Tool definitions for tool-calling prompts ──────────────────────
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "num_results": {"type": "integer", "description": "Number of results to return", "default": 5}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name or coordinates"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Execute Python code in a sandboxed environment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"},
                    "timeout": {"type": "integer", "description": "Max execution time in seconds", "default": 30}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "encoding": {"type": "string", "default": "utf-8"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write"},
                    "content": {"type": "string", "description": "Content to write"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform mathematical calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Mathematical expression to evaluate"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address"},
                    "subject": {"type": "string", "description": "Email subject"},
                    "body": {"type": "string", "description": "Email body text"}
                },
                "required": ["to", "subject", "body"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "database_query",
            "description": "Execute a SQL query on the database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "SQL query to execute"},
                    "database": {"type": "string", "description": "Database name", "default": "main"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Event title"},
                    "start_time": {"type": "string", "description": "Start time in ISO 8601 format"},
                    "end_time": {"type": "string", "description": "End time in ISO 8601 format"},
                    "attendees": {"type": "array", "items": {"type": "string"}, "description": "List of attendee emails"}
                },
                "required": ["title", "start_time", "end_time"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": "Make an HTTP request to an API endpoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                    "url": {"type": "string", "description": "API endpoint URL"},
                    "headers": {"type": "object", "description": "Request headers"},
                    "body": {"type": "string", "description": "Request body (for POST/PUT)"}
                },
                "required": ["method", "url"]
            }
        }
    }
]

# ─── Prompt templates ───────────────────────────────────────────────
TOOL_CALLING_PROMPTS = [
    "What's the weather like in Tokyo and New York right now? Compare them.",
    "Search the web for the latest news about quantum computing and summarize the top 3 results.",
    "Calculate the compound interest on $10,000 at 5% annual rate over 10 years, compounded monthly.",
    "Write a Python script that generates a Fibonacci sequence up to 1000, then execute it.",
    "Read the file 'config.json', update the 'debug' field to true, and write it back.",
    "Find the average temperature in London for the past week and create a calendar event to remind me if it drops below 10°C.",
    "Query the database for all users who signed up in the last 30 days and send a welcome email to the first 5.",
    "Search for Python machine learning tutorials, then write a summary to 'ml_resources.md'.",
    "Make a GET request to the JSONPlaceholder API for posts by user 1, then calculate the average post length.",
    "I need to plan a meeting. Check the weather in San Francisco for tomorrow, then create a calendar event for 2pm-3pm with the team.",
    "Write a Python function that sorts a list using merge sort, execute it with a test case, and save the output to a file.",
    "Search for the current Bitcoin price, calculate how much 0.5 BTC is worth, and log the result to 'crypto_prices.txt'.",
    "Query the database for the top 10 products by revenue, then send an email report to the sales team.",
    "Read 'requirements.txt', search the web for the latest versions of each package, and write an updated file.",
    "Calculate the distance between GPS coordinates (40.7128, -74.0060) and (51.5074, -0.1278), then search for flights between those cities.",
    "Write a data analysis script that reads a CSV, computes basic statistics, and saves a summary. Then execute it.",
    "Check the weather in 3 cities (Paris, Berlin, Madrid) and create calendar events for outdoor activities in the warmest one.",
    "Search for REST API best practices, write a summary document, and then make a sample GET request to demonstrate.",
    "I accidentally deleted some database records. Query the backup database for records from yesterday and help me restore them.",
    "Build a simple web scraping script in Python, run it to get data from a test page, then save the results as JSON.",
]

REASONING_PROMPTS = [
    "A farmer has 100 meters of fencing and wants to enclose a rectangular area next to a river (no fencing needed on the river side). What dimensions maximize the area? Show your step-by-step reasoning.",
    "Three friends split a dinner bill. Alice pays 40% of the total, Bob pays $15 more than Carol. If the total bill is $120, how much does each person pay? Walk through your reasoning.",
    "You have 8 identical-looking coins. One is slightly heavier. Using a balance scale, what's the minimum number of weighings needed to find the heavy coin? Explain your strategy.",
    "A train leaves Station A at 60 mph heading east. Another train leaves Station B (300 miles east of A) at 40 mph heading west. A bird flies at 80 mph back and forth between the trains until they meet. How far does the bird fly? Think step by step.",
    "In a room of 23 people, what's the probability that at least two share a birthday? Derive it step by step.",
    "You're given a 3-gallon jug and a 5-gallon jug. How do you measure exactly 4 gallons? List each step.",
    "A company's revenue grew 15% in year 1, declined 10% in year 2, and grew 20% in year 3. If starting revenue was $1M, what's the final revenue? What's the average annual growth rate?",
    "Design a system to detect fraudulent credit card transactions in real-time. What components would you need? How would you handle false positives? Think through the architecture.",
    "Explain the time complexity of quicksort in the best, average, and worst cases. When would you choose quicksort over mergesort, and vice versa?",
    "You have a 1000-floor building and 2 eggs. Find the highest floor from which an egg can be dropped without breaking, using the minimum number of drops in the worst case. Explain your approach.",
    "A company has 5 projects and 3 teams. Each project requires different skills. How would you assign projects to teams to minimize total completion time? Describe your approach.",
    "Explain how a transformer attention mechanism works, from the input embeddings to the output. Include the mathematical formulation of scaled dot-product attention.",
    "You need to design a URL shortener like bit.ly. Walk through the system design: data model, hashing strategy, redirect flow, analytics, and scaling considerations.",
    "Prove that the square root of 2 is irrational using proof by contradiction. Then explain why this matters in computer science (floating point representation).",
    "A database has 10 billion rows. You need to find all duplicate entries efficiently. Compare at least 3 approaches with their tradeoffs.",
    "You're debugging a production system that's intermittently slow. CPU is normal, memory is normal, but p99 latency spiked 10x. Walk through your debugging methodology step by step.",
    "Explain the CAP theorem with concrete examples. If you're building a chat application, which tradeoff would you make and why?",
    "Design a rate limiter that handles 1M requests/second across 100 servers. Consider: token bucket vs sliding window, distributed coordination, and edge cases.",
    "You have a dataset of 1M images. Design a pipeline to train an image classifier, including data augmentation, model selection, training strategy, and evaluation. What pitfalls should you watch for?",
    "A recursive function has T(n) = 2T(n/2) + n. Solve the recurrence using the Master Theorem, then verify by expanding the recursion tree.",
]

INSTRUCTION_PROMPTS = [
    "Explain quantum computing to a 10-year-old. Use simple analogies.",
    "Write a detailed guide on setting up a CI/CD pipeline with GitHub Actions for a Python project.",
    "Compare and contrast microservices vs monolithic architecture. When should you choose each?",
    "Write a Python implementation of a red-black tree with insert and delete operations. Include comments explaining each rotation.",
    "Explain the differences between TCP and UDP. Give real-world examples of when each is preferred.",
    "Create a comprehensive cheat sheet for Git commands, organized by workflow (branching, merging, rebasing, cherry-picking).",
    "Explain how HTTPS works, from the initial handshake to encrypted data transfer. Include the role of certificates and certificate authorities.",
    "Write a tutorial on building a REST API with FastAPI, including authentication, rate limiting, and database integration.",
    "Explain the internals of Python's garbage collector. How does reference counting work with cycle detection?",
    "Compare PostgreSQL, MongoDB, and Redis. When would you use each? Include performance characteristics and data model tradeoffs.",
    "Write a guide on optimizing PyTorch training: mixed precision, gradient accumulation, data loading, and distributed training.",
    "Explain how DNS resolution works, step by step, from typing a URL to receiving the IP address.",
    "Create a complete guide to writing Dockerfiles: best practices, multi-stage builds, security considerations, and common mistakes.",
    "Explain the mathematics behind backpropagation in neural networks. Start from the chain rule and build up to a full example.",
    "Write a comprehensive overview of modern CSS layout: Flexbox vs Grid, when to use each, with practical examples.",
    "Explain how database indexes work internally (B-trees, hash indexes, bitmap indexes). When do indexes hurt performance?",
    "Write a guide on Kubernetes basics: pods, services, deployments, and ingress. Include a complete example deploying a web app.",
    "Explain the Linux boot process from BIOS/UEFI to user space. What happens at each stage?",
    "Create a guide on writing memory-safe Rust code. Explain ownership, borrowing, and lifetimes with examples.",
    "Explain how LLMs (Large Language Models) work, from tokenization to attention to generation. Include the role of temperature and top-p sampling.",
]

AGENTIC_PROMPTS = [
    "I have a CSV file 'sales_data.csv' with columns: date, product, quantity, price. Write a complete analysis: load the data, clean it, find trends, create visualizations, and generate a report. Execute each step.",
    "Help me debug this issue: our API endpoint /api/users returns 500 errors intermittently. Walk me through a systematic debugging process, checking logs, database connections, and code.",
    "I need to migrate our PostgreSQL database to a new schema. The users table needs to be split into users and profiles. Plan the migration, write the SQL, handle data transfer, and verify integrity.",
    "Set up a complete monitoring solution: collect metrics from our web app, set up alerts for high latency and error rates, and create a dashboard. Walk through each step.",
    "Our deployment failed. Check the CI logs, identify the failing test, find the bug in the code, fix it, and verify the fix passes. Show your complete workflow.",
    "I need to refactor this legacy codebase from callbacks to async/await. Plan the refactor, identify all callback patterns, convert them, update tests, and verify nothing breaks.",
    "Build a complete ETL pipeline: extract data from a REST API, transform it (clean, normalize, aggregate), and load it into a database. Include error handling and retry logic.",
    "Help me optimize our slow database queries. Profile the current queries, identify bottlenecks, suggest indexes, rewrite the worst queries, and benchmark the improvements.",
    "I need to implement a feature flag system. Design it, implement the backend, add SDK integration, set up gradual rollout, and add monitoring. Walk through each phase.",
    "Our web app has a memory leak. Walk me through profiling it: take heap snapshots, identify the leak source, implement the fix, and verify memory usage stabilizes.",
    "Plan and execute a zero-downtime database migration from MySQL to PostgreSQL. Include schema mapping, data migration, application code changes, and rollback strategy.",
    "Implement a complete authentication system: user registration, login, JWT tokens, refresh tokens, password reset, and 2FA. Walk through each component.",
    "Our microservice is failing under load. Perform a load test, identify the bottleneck, implement caching and connection pooling, and verify the improvement.",
    "Build a CI/CD pipeline from scratch for a monorepo: detect changed packages, run targeted tests, build affected services, deploy with canary releases.",
    "I need to implement real-time notifications. Design the system (WebSocket vs SSE), implement the server, build the client handler, add persistence, and handle reconnection.",
]

def get_prompts(category, n):
    """Get n prompts for a given category, cycling if needed."""
    templates = {
        "tool_calling": TOOL_CALLING_PROMPTS,
        "reasoning": REASONING_PROMPTS,
        "instruction": INSTRUCTION_PROMPTS,
        "agentic": AGENTIC_PROMPTS,
    }
    if category not in templates:
        raise ValueError(f"Unknown category: {category}. Choose from: {list(templates.keys())}")

    pool = templates[category]
    # Cycle through prompts, adding variation with index
    prompts = []
    for i in range(n):
        base = pool[i % len(pool)]
        if i >= len(pool):
            # Add variation to repeated prompts
            variations = [
                f"{base} Be concise.",
                f"{base} Provide a detailed explanation.",
                f"{base} Think step by step before answering.",
                f"Here's a challenge: {base}",
                f"{base} Consider edge cases.",
            ]
            base = variations[i % len(variations)]
        prompts.append(base)
    return prompts


def get_system_prompt(category):
    """Get system prompt based on category."""
    if category == "tool_calling":
        return (
            "You are a helpful assistant with access to tools. When the user's request "
            "requires using a tool, call the appropriate function. You can chain multiple "
            "tool calls to accomplish complex tasks. Always explain your reasoning before "
            "making tool calls, and summarize results after."
        )
    elif category == "reasoning":
        return (
            "You are a brilliant problem solver. Think through problems step by step, "
            "showing your complete reasoning process. Break complex problems into smaller "
            "parts. Verify your answers when possible."
        )
    elif category == "instruction":
        return (
            "You are a knowledgeable technical expert. Provide clear, accurate, and "
            "comprehensive explanations. Use examples to illustrate concepts. Organize "
            "your response with headers and structure when appropriate."
        )
    elif category == "agentic":
        return (
            "You are an expert software engineer acting as an autonomous agent. You have "
            "access to tools for reading/writing files, running code, querying databases, "
            "and making HTTP requests. Plan your approach, execute each step, verify results, "
            "and handle errors gracefully. Show your complete workflow."
        )
    return "You are a helpful assistant."


def call_teacher(api_key, system_prompt, user_prompt, category, max_retries=3):
    """Call Step 3.5 Flash via OpenRouter and return the completion."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/marco-moe",
        "X-Title": "Marco MoE Distillation",
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.9,
    }

    # Add tools for tool_calling and agentic categories
    if category in ("tool_calling", "agentic"):
        payload["tools"] = random.sample(TOOL_DEFINITIONS, min(5, len(TOOL_DEFINITIONS)))

    for attempt in range(max_retries):
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code == 429:
                wait = min(2 ** attempt * 5, 60)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()

            choice = data["choices"][0]
            message = choice["message"]

            # Extract text content and any tool calls
            result = {
                "content": message.get("content", ""),
                "tool_calls": None,
                "finish_reason": choice.get("finish_reason", ""),
            }

            if "tool_calls" in message and message["tool_calls"]:
                result["tool_calls"] = [
                    {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    }
                    for tc in message["tool_calls"]
                ]

            # Get usage stats
            usage = data.get("usage", {})
            result["input_tokens"] = usage.get("prompt_tokens", 0)
            result["output_tokens"] = usage.get("completion_tokens", 0)

            return result

        except requests.exceptions.Timeout:
            print(f"  Timeout on attempt {attempt+1}/{max_retries}")
            time.sleep(2)
        except requests.exceptions.RequestException as e:
            print(f"  Error on attempt {attempt+1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    return None


def format_for_sft(system_prompt, user_prompt, teacher_response, category):
    """Format a (system, user, assistant) triple for SFT training."""
    record = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    }

    # Build assistant message
    assistant_content = teacher_response["content"] or ""

    # If there are tool calls, format them into the text
    if teacher_response.get("tool_calls"):
        tool_text_parts = []
        for tc in teacher_response["tool_calls"]:
            tool_text_parts.append(
                f'<tool_call>\n{{"name": "{tc["name"]}", "arguments": {tc["arguments"]}}}\n</tool_call>'
            )
        tool_text = "\n".join(tool_text_parts)
        if assistant_content:
            assistant_content = f"{assistant_content}\n\n{tool_text}"
        else:
            assistant_content = tool_text

    record["messages"].append({"role": "assistant", "content": assistant_content})
    record["category"] = category
    record["teacher"] = MODEL
    record["input_tokens"] = teacher_response.get("input_tokens", 0)
    record["output_tokens"] = teacher_response.get("output_tokens", 0)

    return record


def main():
    parser = argparse.ArgumentParser(description="Generate distillation data from Step 3.5 Flash")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--category", choices=["tool_calling", "reasoning", "instruction", "agentic", "all"],
                       default="all", help="Prompt category")
    parser.add_argument("--n", type=int, default=1000, help="Number of samples per category")
    parser.add_argument("--workers", type=int, default=8, help="Parallel API workers")
    parser.add_argument("--from-prompts", help="Load custom prompts from JSONL (fields: prompt, system, category)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output file")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: Set OPENROUTER_API_KEY environment variable")
        print("  export OPENROUTER_API_KEY=sk-or-...")
        sys.exit(1)

    # Build prompt list
    if args.from_prompts:
        prompts = []
        with open(args.from_prompts) as f:
            for line in f:
                rec = json.loads(line)
                prompts.append({
                    "prompt": rec["prompt"],
                    "system": rec.get("system", "You are a helpful assistant."),
                    "category": rec.get("category", "custom"),
                })
    else:
        categories = ["tool_calling", "reasoning", "instruction", "agentic"] if args.category == "all" else [args.category]
        prompts = []
        for cat in categories:
            cat_prompts = get_prompts(cat, args.n)
            system = get_system_prompt(cat)
            for p in cat_prompts:
                prompts.append({"prompt": p, "system": system, "category": cat})

    # Resume support
    done = 0
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            done = sum(1 for _ in f)
        prompts = prompts[done:]
        print(f"Resuming from {done} completed samples")

    print(f"Generating {len(prompts)} samples with {args.workers} workers")
    print(f"Teacher model: {MODEL}")
    print(f"Output: {args.output}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    total_input_tokens = 0
    total_output_tokens = 0
    completed = done
    failed = 0
    start_time = time.time()

    mode = "a" if args.resume else "w"
    with open(args.output, mode) as out_f:
        # Process in batches to show progress
        batch_size = args.workers * 4

        for batch_start in range(0, len(prompts), batch_size):
            batch = prompts[batch_start:batch_start + batch_size]

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {}
                for item in batch:
                    future = executor.submit(
                        call_teacher, api_key, item["system"], item["prompt"], item["category"]
                    )
                    futures[future] = item

                for future in as_completed(futures):
                    item = futures[future]
                    result = future.result()

                    if result and (result["content"] or result.get("tool_calls")):
                        record = format_for_sft(
                            item["system"], item["prompt"], result, item["category"]
                        )
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_f.flush()

                        total_input_tokens += result.get("input_tokens", 0)
                        total_output_tokens += result.get("output_tokens", 0)
                        completed += 1
                    else:
                        failed += 1

                    total = completed + failed - done
                    if total % 10 == 0:
                        elapsed = time.time() - start_time
                        rate = total / elapsed if elapsed > 0 else 0
                        cost = total_input_tokens / 1e6 * 0.10 + total_output_tokens / 1e6 * 0.30
                        print(f"  [{completed}/{len(prompts)+done}] "
                              f"{rate:.1f} samples/s  "
                              f"tokens: {total_input_tokens/1e6:.2f}M in + {total_output_tokens/1e6:.2f}M out  "
                              f"cost: ${cost:.2f}  "
                              f"failed: {failed}")

    elapsed = time.time() - start_time
    cost = total_input_tokens / 1e6 * 0.10 + total_output_tokens / 1e6 * 0.30

    print(f"\nDone!")
    print(f"  Completed: {completed}")
    print(f"  Failed: {failed}")
    print(f"  Time: {elapsed/60:.1f} min")
    print(f"  Tokens: {total_input_tokens/1e6:.2f}M input + {total_output_tokens/1e6:.2f}M output")
    print(f"  Cost: ${cost:.2f}")
    print(f"  Output: {args.output}")


if __name__ == "__main__":
    main()
