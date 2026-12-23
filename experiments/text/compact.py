"""Compact frozen-encoder runs for SST, MOSI and CH-SIMS v1."""

import argparse

from native import basic, build_gate, evaluate_one, extract, fresh


def run(lang):
    net, tokenizer = fresh(lang)
    datasets = ("sst", "mosi") if lang == "en" else ("sims",)
    targets = datasets if lang == "en" else ("simt", "sims")
    for split in ("train", "valid"):
        for dataset in datasets:
            for prompt in range(3):
                extract(net, tokenizer, dataset, split, prompt, features=(prompt == 0))
    build_gate(net, tokenizer, datasets[0], "base")
    # The early compact axes and validation scores were reproduced on CPU.
    # Keep the original extraction device for test scores and later programs.
    test_device = next(net.parameters()).device
    net.cpu()
    for split in ("valid", "test"):
        if split == "test":
            net.to(test_device)
            for dataset in datasets:
                for prompt in range(3):
                    extract(
                        net, tokenizer, dataset, split, prompt, features=(prompt == 0)
                    )
        for task in targets:
            for n in (2, 3):
                basic(task, n, split, "base")
                evaluate_one(net, tokenizer, task, n, "base", split)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("language", choices=("en", "zh"))
    run(p.parse_args().language)
