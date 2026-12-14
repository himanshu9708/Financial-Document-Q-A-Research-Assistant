from pathlib import Path


def valid_pdf(name):
    return (
        isinstance(name, str)
        and Path(name).name == name
        and "\\" not in name
        and Path(name).suffix.lower() == ".pdf"
    )
