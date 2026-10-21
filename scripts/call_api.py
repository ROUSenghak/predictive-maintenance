import json
from urllib.request import Request, urlopen

from fd001.data import COLUMNS, load_training, project_root

data = load_training(project_root())

history = data.loc[
    (data.engine_id == 4) & (data.cycle <= 70),
    COLUMNS,
]

payload = {
    "history": history.to_dict(orient="records"),
}

request = Request(
    url="http://127.0.0.1:8000/predict",
    data=json.dumps(payload, allow_nan=False).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urlopen(request, timeout=30) as response:
    result = json.load(response)

print(json.dumps(result, indent=2))