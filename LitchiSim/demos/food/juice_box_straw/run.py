"""Unfold the straw, rupture the seal and squeeze the carton."""

from demos._bimanual.workflow import launch


def main(argv=None, prog=None):
    launch(__package__, ("straw", "widegap", "nosqueeze", "tough"), argv, prog)


if __name__ == "__main__":
    main()
