"""Browse extracted evidence for manual annotation."""

import argparse

from src.utils.config import config, read

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword", default="")
    parser.add_argument("--page", type=int)
    c = config(parser)
    for row in read(c.chunks):
        if (
            c.page is None or c.page == row["page_num"]
        ) and c.keyword.casefold() in row["text"].casefold():
            print(row["chunk_id"], row["text"], sep="\n", end="\n\n")
