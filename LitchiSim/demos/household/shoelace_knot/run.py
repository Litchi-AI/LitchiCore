"""Tie an overhand starting knot using the index finger and thumb."""

from demos._bimanual.workflow import launch


def main(argv=None, prog=None):
    launch(__package__, ("knot", "untied"), argv, prog)


if __name__ == "__main__":
    main()
