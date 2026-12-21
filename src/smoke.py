"""Run all stages offline with a tiny fixture."""

from src.data_gen.generate_synthetic import generate
from src.data_gen.mine_hard_negatives import mine
from src.evaluation.plot_results import plot
from src.evaluation.run_benchmark import PIPELINES, benchmark
from src.ingestion.build_indexes import build
from src.ingestion.parse_and_chunk import parse
from src.training import train_embedder, train_reranker, train_rewriter
from src.utils.config import config
from src.utils.seeding import release


def prepare(c) -> None:
    if not c.smoke_test:
        raise ValueError("Pass --smoke-test")
    for stage in (
        parse,
        build,
        generate,
        mine,
        train_embedder.run,
        train_rewriter.train,
        train_reranker.train,
    ):
        print(stage.__module__, flush=True)
        stage(c)
        release()


def smoke(c) -> None:
    prepare(c)
    c.pipelines = list(PIPELINES)
    c.resume = False
    benchmark(c)
    plot(c)


if __name__ == "__main__":
    smoke(config())
