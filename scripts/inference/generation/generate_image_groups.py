"""Sample completions for image prompts from an OpenAI-compatible server and price them with a config's reward terms.

At ``--num_generations 1 --temperature 0`` the logged mean reward is an evaluation score; at several sampled
completions the parquet it writes is an offline-GRPO dataset (``prompt``, ``images``, ``completions``, ``rewards``)."""

import argparse
import asyncio
import json

from halo.entrypoints.image_group_generation import run_image_group_generation
from halo.log import configure_cli_logging
from scripts.cli_arguments import add_openai_endpoint_args
from scripts.inference.inference_arguments import DEFAULT_MAX_WORKERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_openai_endpoint_args(parser, model_help="served model name")
    parser.add_argument("--dataset", required=True, help="local .parquet/.jsonl of prompt, images and answer rows")
    parser.add_argument("--output_path", required=True, help="parquet file to write")
    parser.add_argument("--rewards_config", required=True, help="YAML whose 'rewards' list prices each completion")
    parser.add_argument(
        "--images_field", default="images", help="column of each row's images, written as images (default: images)"
    )
    parser.add_argument("--answer_field", default="answer", help="column the graders read (default: answer)")
    parser.add_argument("--num_generations", type=int, default=1, help="completions per row (default: 1)")
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default: 0.0)")
    parser.add_argument("--max_tokens", type=int, default=1024, help="completion cap (default: 1024)")
    parser.add_argument(
        "--max_workers", type=int, default=DEFAULT_MAX_WORKERS, help="requests in flight (default: %(default)s)"
    )
    parser.add_argument("--limit", type=int, default=0, help="first N rows only (default: all)")
    parser.add_argument(
        "--chat_template_kwargs",
        type=json.loads,
        default=None,
        help="JSON the server passes to the chat template, e.g. '{\"enable_thinking\": false}'",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_cli_logging()
    asyncio.run(run_image_group_generation(args))


if __name__ == "__main__":
    main()
