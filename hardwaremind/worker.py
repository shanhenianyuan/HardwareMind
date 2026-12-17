import json
import sys
from contextlib import redirect_stdout

from .runner import WORK
from .workloads import Skip

if __name__ == "__main__":
    name, arg = json.load(sys.stdin)
    try:
        with redirect_stdout(sys.stderr):
            note, rates, *extra = WORK[name](arg)
        result = dict(
            status="ok", note=note, rates=rates, details=extra[0] if extra else {}
        )
    except Skip as exc:
        result = dict(status="skipped", note=str(exc))
    except Exception as exc:
        result = dict(status="error", note=str(exc))
    print(json.dumps(result))
