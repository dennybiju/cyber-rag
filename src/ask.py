"""Ask one question. Run: python -m src.ask "How long should a password be?" [--mode llm]"""
import argparse

from .answer import LLMAnswerer
from .config import load_env
from .pipeline import RAG

load_env()
parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--index", default="index")
parser.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
args = parser.parse_args()
llm = LLMAnswerer.from_env() if args.mode == "llm" else None
result = RAG.load(args.index).ask(args.question, args.mode, llm=llm)
if result.abstained:
    print(f"I can't find this in the loaded documents. ({result.reason})")
    for c in result.closest:
        print(f"  closest: {c['title']} ({c['locator']})")
else:
    print(result.answer)
    for c in result.citations:
        print(f"\n[{c['n']}] {c['title']} ({c['locator']})\n    {c['text'][:300]}")
