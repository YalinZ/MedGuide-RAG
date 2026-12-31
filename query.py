"""Command-line entry point; all RAG and configuration logic lives in the service."""

import argparse
import sys

from rag_service import medical_rag_query


def main() -> None:
    # PDF quotations may contain characters outside the Windows legacy code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="带指南引用的临床资料问答")
    parser.add_argument("question", nargs="?", help="省略时交互输入问题")
    args = parser.parse_args()
    question = args.question if args.question is not None else input("请输入您的问题：")
    print(medical_rag_query(question))


if __name__ == "__main__":
    main()
