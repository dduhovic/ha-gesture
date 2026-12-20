"""python -m gesture {collect,train,detect} --help"""
import argparse
import logging
import os
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """KEY=value lines from .env into the environment (real environment variables win)."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m gesture", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    from . import collect, detect, train
    for name, module, help_text in [
        ("collect", collect, "record labelled hand samples from a camera, video or images"),
        ("train", train, "train the gesture model on recorded samples"),
        ("detect", detect, "run live gesture detection"),
    ]:
        p = sub.add_parser(name, help=help_text, description=module.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        module.add_arguments(p)
        p.set_defaults(func=module.run)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
