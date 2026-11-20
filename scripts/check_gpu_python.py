"""Fail before package installation when Delta selected an unsupported interpreter."""
import sys


def check_python(version=None):
    version = sys.version_info[:2] if version is None else tuple(version[:2])
    if version not in ((3, 11), (3, 12)):
        raise ValueError(
            "This GPU environment requires Python 3.11 or 3.12; detected {}.{}. "
            "On Delta, discover the current Python modules with "
            "module spider miniforge3-python (new Cray environment) or module spider python. "
            "Create/select Python 3.11 or 3.12 and set PYTHON_BIN to that interpreter. "
            "Choose a fresh --venv path if the existing environment uses Python 3.9. "
            "Activating a newer system Python does not upgrade an existing venv."
            .format(*version)
        )


if __name__ == "__main__":
    try:
        check_python()
    except ValueError as error:
        print("ERROR: {}\nInterpreter: {}".format(error, sys.executable), file=sys.stderr)
        sys.exit(2)
