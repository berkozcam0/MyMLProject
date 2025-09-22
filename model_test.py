import pickle
import pandas as pd

# Modeli yükle
with open("FinalProject2.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model"]

# Scaled test seti oku
X_test_scaled = pd.read_csv("X_test_scaled.csv").values  # <-- values ekledik

# Ridge kısmını al
ridge_model = model.named_steps["ridge"]

# Tahmin
preds = ridge_model.predict(X_test_scaled)
print(preds[:10])



