"""Print the command entry points for the AMFLM package."""


def main() -> None:
    print(
        "\n".join(
            [
                "AMFLM commands (run from the repository root):",
                "  python -m amflm.train --demo --epochs 3",
                "  python -m amflm.train --config configs/amflm.yaml --dataset esol --seed 42",
                "  python -m amflm.train --config configs/smoke.yaml",
                "  python -m amflm.baselines --config configs/amflm.yaml --dataset esol",
                "  python -m amflm.experiments --config configs/amflm.yaml --datasets esol --seeds 42",
                "  python -m amflm.aggregate runs",
                "  python -m amflm.evaluate runs/<dataset>/<ablation>/seed_<seed>/checkpoint.pt",
                "  python -m amflm.features",
            ]
        )
    )


if __name__ == "__main__":
    main()
