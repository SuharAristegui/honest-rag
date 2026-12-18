"""Command line: honest-rag ask FOLDER "question" [--llm MODEL]"""

from __future__ import annotations

import argparse
import sys
import textwrap


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="honest-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question, or start a session without one")
    ask.add_argument("folder", help="folder with .md, .rst, .txt or .pdf files")
    ask.add_argument("question", nargs="?")
    ask.add_argument("--llm", metavar="MODEL", help="write the answer with this model, e.g. qwen2.5:3b")
    ask.add_argument("--sources", type=int, default=4, help="number of passages to use (default 4)")
    args = parser.parse_args(argv)

    from .pipeline import HonestRAG  # slow import, so --help stays fast

    try:
        print("Reading documents...", file=sys.stderr)
        rag = HonestRAG.from_folder(args.folder)
        print(f"{len(rag.passages)} passages ready.", file=sys.stderr)
        if args.question:
            show(rag.ask(args.question, args.sources, args.llm))
            return 0
        while question := input("\nQuestion (Enter to leave): ").strip():
            show(rag.ask(question, args.sources, args.llm))
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        pass
    return 0


def show(answer) -> None:
    print("\n" + textwrap.fill(answer.text, 88))
    if answer.warning:
        print(f"Warning: {answer.warning}")
    print("\nSources:" if answer.answered else "\nClosest passages found:")
    for i, result in enumerate(answer.sources, 1):
        print(f"  [{i}] {result.passage.citation}  (score {result.score:.1f})")


if __name__ == "__main__":
    sys.exit(main())
