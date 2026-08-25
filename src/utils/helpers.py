import joblib, os

def save_object(file_path: str, obj):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(obj, file_path)

def load_object(file_path: str):
    return joblib.load(file_path)

