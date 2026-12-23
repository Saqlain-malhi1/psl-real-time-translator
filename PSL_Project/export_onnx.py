import json
import os
import pickle
import torch
import torch.nn as nn


class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(SignLanguageLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        return out


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "sign_model.pth")
    labels_path = os.path.join(base_dir, "processed_data", "label_classes.pkl")

    out_dir = os.path.join(base_dir, "web", "public", "model")
    os.makedirs(out_dir, exist_ok=True)

    with open(labels_path, "rb") as f:
        classes = list(pickle.load(f))

    checkpoint = torch.load(model_path, map_location="cpu")
    input_size = int(checkpoint["input_size"])
    hidden_size = int(checkpoint["hidden_size"])
    num_layers = int(checkpoint["num_layers"])
    num_classes = int(checkpoint["num_classes"])

    model = SignLanguageLSTM(input_size, hidden_size, num_layers, num_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dummy_input = torch.zeros(1, 60, input_size, dtype=torch.float32)
    onnx_path = os.path.join(out_dir, "sign_model.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    labels_json_path = os.path.join(out_dir, "labels.json")
    with open(labels_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": [str(c) for c in classes],
                "input_size": input_size,
                "sequence_length": 60,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    size_kb = os.path.getsize(onnx_path) / 1024.0
    print(f"Exported ONNX model to {onnx_path} ({size_kb:.1f} KB)")
    print(f"Exported {len(classes)} labels to {labels_json_path}")


if __name__ == "__main__":
    main()
