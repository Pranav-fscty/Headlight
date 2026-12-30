"""Prints the API schema. The frontend turns it into TypeScript types."""

import json

from headlight.main import app

if __name__ == "__main__":
    print(json.dumps(app.openapi(), indent=2, sort_keys=True))
