"""Draw the yolk into the bottle, tilt it and release it into a second bowl."""

from demos._bimanual.workflow import launch


def main(argv=None, prog=None):
    launch(__package__, ("yolk", "upright"), argv, prog)


if __name__ == "__main__":
    main()
