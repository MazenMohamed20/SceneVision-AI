import sys
from pathlib import Path

# The project keeps its modules in src/ and imports them as flat names
# (`from model import create_model`), which is how app.py, evaluate.py and
# predict.py are meant to be run. Put src/ on the path the same way.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
