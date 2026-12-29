"""Build descriptors for a new corpus before collecting graphs or references."""

from nfm424.io import check_output, read_table, write_table
from nfm424.layout import DESCRIPTOR_TABLE, LITERATURE, intermediate_path
from nfm424.literature import descriptors, extraction

from .runtime import options, parser


def main() -> None:
    """Combine the three primary extraction archives and calculate the O3 descriptors."""
    args = parser(__doc__).parse_args()
    check_output(args.data, args.out)
    root = args.data / LITERATURE
    index = read_table(root / "abstracts.csv.gz", dtype={"id": str})
    model = options()["extraction"]["model"]
    rows, *_ = extraction.build_table(root, index, model)
    path = intermediate_path(args.out, DESCRIPTOR_TABLE)
    check_output(args.data, path)
    write_table(descriptors.calculate(args.data, rows), path)


if __name__ == "__main__":
    main()
