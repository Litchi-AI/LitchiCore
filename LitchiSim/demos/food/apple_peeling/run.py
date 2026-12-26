"""Rotate the held apple against the swivelling blade and resolve the strip."""

from demos._bimanual.workflow import launch


def main(argv=None, prog=None):
    launch(__package__, ("apple", "shallow"), argv, prog)


if __name__ == "__main__":
    main()
