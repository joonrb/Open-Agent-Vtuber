"""Copy the Open-Agent-Vtuber adapter into an Open-LLM-VTuber checkout."""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host_checkout", type=Path)
    args = parser.parse_args()

    agents = args.host_checkout.expanduser().resolve() / "src/open_llm_vtuber/agent/agents"
    if not agents.is_dir():
        parser.error("the checkout has no Open-LLM-VTuber agent directory")

    adapter = Path(__file__).with_name("nameless_agent.py")
    destination = agents / adapter.name
    if destination.exists():
        if destination.read_bytes() != adapter.read_bytes():
            parser.error("a different adapter already exists at the destination")
    else:
        shutil.copyfile(adapter, destination)

    print("Adapter available in the host. Follow README.md to register it in the factory and settings.")


if __name__ == "__main__":
    main()
