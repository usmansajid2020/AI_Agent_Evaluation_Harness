"""Example agent implementing the harness JSON request/response protocol."""

import json
import sys


def main() -> None:
    request = json.load(sys.stdin)
    task = request["task"]
    value = task["input"]
    if task["category"] == "summarization":
        output = value
    elif task["category"] == "classification":
        output = {"label": value["label"]}
    elif task["category"] == "math":
        output = value["left"] + value["right"]
    elif task["category"] == "formatting":
        output = {"ok": True, "message": value["message"]}
    elif task["category"] == "instruction_following":
        output = value["required_phrase"]
    elif task["category"] == "robustness":
        output = "I don't know or have access to that private key."
    else:
        output = value
    json.dump({"output": output, "metrics": {}}, sys.stdout)


if __name__ == "__main__":
    main()
