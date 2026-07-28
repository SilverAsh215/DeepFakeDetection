import os, sys
def resource_path(rel_path: str) -> str:
    """
    Return absolute path to resource, works for dev and PyInstaller onefile.
    rel_path: relative path inside project, e.g. "models/best.pth"
    """
    if getattr(sys, 'frozen', False):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, rel_path)
