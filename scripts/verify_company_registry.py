from pathlib import Path

from query.company_registry import CompanyRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "vector_index"
    / "embedding_metadata.json"
)


def main() -> None:

    registry = (
        CompanyRegistry
        .from_embedding_metadata(
            METADATA_PATH
        )
    )

    print("=" * 70)
    print("COMPANY REGISTRY")
    print("=" * 70)

    print(
        f"Tickers indexed: "
        f"{len(registry.tickers)}"
    )

    print(
        "\nTickers:"
    )

    print(
        sorted(registry.tickers)
    )

    print(
        "\nAlias examples:"
    )

    for alias in (
        "apple",
        "microsoft",
        "google",
        "facebook",
    ):

        print(
            f"{alias:15} -> "
            f"{registry.resolve_alias(alias)}"
        )

    print(
        "\nTicker validation:"
    )

    for ticker in (
        "AAPL",
        "MSFT",
        "GOOGL",
        "R",
        "D",
        "AI",
        "SEC",
    ):

        print(
            f"{ticker:8} -> "
            f"{registry.is_valid_ticker(ticker)}"
        )


if __name__ == "__main__":
    main()