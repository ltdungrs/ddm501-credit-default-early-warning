"""Serve another registered version, for example to roll back: python -m pipeline.promote --version 1"""

import argparse

from pipeline.tracking import promote

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    print("released", promote(parser.parse_args().version), "- restart the api service to load it")
