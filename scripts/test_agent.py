import argparse
import json
from src.agent import SupportAgent

PROMPTS = [
    "Can I return order ORD-1002 if I changed my mind?",
    "My order ORD-1003 is way past its estimated delivery date. Please check it and open an escalation ticket.",
    "Do you accept Bitcoin payments?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["gemini", "groq"], default="gemini")
    args = parser.parse_args()

    agent = SupportAgent(provider=args.provider)
    for prompt in PROMPTS:
        print("\n" + "=" * 70)
        print(f"PROMPT: {prompt}")
        result = agent.run(prompt)
        print(f"PROVIDER: {result['provider']}")
        print(f"ANSWER:\n{result['answer']}")
        print(f"CITATIONS: {json.dumps(result['citations'], indent=2)}")
        print(f"TOOLS CALLED: {json.dumps(result['tools_called'], indent=2)}")


if __name__ == "__main__":
    main()