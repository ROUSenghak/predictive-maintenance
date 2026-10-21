import json
import joblib

from fd001.data import COLUMNS, load_training, project_root
from fd001.final_procedure import verify_freeze

root = project_root()
frozen = root / "artifacts/frozen"

# Check the saved model, inference code, and dependency versions.
verify_freeze(root, frozen)

# Load the repository's trusted prediction pipeline.
model = joblib.load(frozen / "model/predictor.joblib")

# Choose an engine excluded from this model's fitting.
split = json.loads((frozen / "split.json").read_text())
engine_id = split["evaluation"][0]

data = load_training(root)
observed_history = data.loc[
    (data.engine_id == engine_id) & (data.cycle <= 70),
    COLUMNS,
].copy()

# Only observed measurements enter prediction.
predicted_rul, padded_cycles = model.predict_history(observed_history)

print(f"Engine: {engine_id}")
print("Observed through cycle: 70")
print(f"Predicted remaining life: {predicted_rul:.2f} cycles")
print(f"Padded observations: {padded_cycles}")