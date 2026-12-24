"""visa-rag serve | ask "question" | fetch"""

import argparse
import json

from . import config


def main() -> None:
    parser = argparse.ArgumentParser(prog="visa-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the API and the demo page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    ask = commands.add_parser("ask", help="answer one question in the terminal")
    ask.add_argument("question")
    commands.add_parser("fetch", help="download the official pages again (needs the `fetch` group)")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("visa_rag.app:app", host=args.host, port=args.port)
    elif args.command == "ask":
        from .answer import Assistant
        from .corpus import load
        from .llm import connect
        from .search import Search

        result = Assistant(Search(load(config.CORPUS)), connect()).ask(args.question)
        print(json.dumps(result.public(), ensure_ascii=False, indent=2))
    else:
        from .fetch import fetch

        fetch(config.CORPUS)


if __name__ == "__main__":
    main()
