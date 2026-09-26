import os
import numpy as np
import pickle

# Define paths
base_dir = r"c:\Users\SM Trader\Downloads\archive (1)\PakistanSignLanguageDatasetV2\PakistanSignLanguageDatasetV2"
data_sources = ["laptop_data", "mobile_data", "webcam_data"]
output_dir = r"c:\Users\SM Trader\Downloads\archive (1)\PSL_Project\processed_data"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

sequences = []
labels = []
frames_per_sequence = 60

print("Starting data extraction...")

# We will collect all available classes first to ensure consistency
all_classes = set()
for source in data_sources:
    source_path = os.path.join(base_dir, source)
    if os.path.exists(source_path):
        classes = [c for c in os.listdir(source_path) if os.path.isdir(os.path.join(source_path, c))]
        all_classes.update(classes)

all_classes = sorted(list(all_classes))
print(f"Found {len(all_classes)} classes total.")

# Iterate through all sources and extract data
for source in data_sources:
    source_path = os.path.join(base_dir, source)
    if not os.path.exists(source_path):
        print(f"Warning: {source_path} does not exist. Skipping.")
        continue
        
    print(f"\nProcessing {source}...")
    
    classes = os.listdir(source_path)
    for sign_class in classes:
        class_path = os.path.join(source_path, sign_class)
        
        if not os.path.isdir(class_path):
            continue
            
        samples = os.listdir(class_path)
        
        for sample in samples:
            sample_path = os.path.join(class_path, sample)
            
            if not os.path.isdir(sample_path):
                continue
                
            sequence = []
            valid_sequence = True
            
            for frame_num in range(frames_per_sequence):
                frame_path = os.path.join(sample_path, f"{frame_num}.npy")
                
                if os.path.exists(frame_path):
                    try:
                        res = np.load(frame_path)
                        sequence.append(res)
                    except Exception as e:
                        print(f"Error loading {frame_path}: {e}")
                        valid_sequence = False
                        break
                else:
                    valid_sequence = False
                    break
                    
            if valid_sequence and len(sequence) == frames_per_sequence:
                sequences.append(sequence)
                labels.append(sign_class)

print(f"\nExtraction complete. Total valid sequences: {len(sequences)}")

X = np.array(sequences)
y = np.array(labels)

print(f"Feature array shape (X): {X.shape}")
print(f"Labels array shape (y): {y.shape}")

# Custom LabelEncoder replacement
classes_sorted = sorted(list(set(labels)))
label_to_idx = {c: i for i, c in enumerate(classes_sorted)}
y_encoded = np.array([label_to_idx[lbl] for lbl in labels])

# Save label classes for decoding predictions later
with open(os.path.join(output_dir, 'label_classes.pkl'), 'wb') as f:
    pickle.dump(classes_sorted, f)
print("Saved label encoder.")

# Custom train_test_split replacement (80% / 20%)
indices = np.arange(len(X))
np.random.seed(42)
np.random.shuffle(indices)

X_shuffled = X[indices]
y_shuffled = y_encoded[indices]

split_idx = int(len(X) * 0.8)
X_train = X_shuffled[:split_idx]
X_test = X_shuffled[split_idx:]
y_train = y_shuffled[:split_idx]
y_test = y_shuffled[split_idx:]

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# Save the processed data arrays
print("\nSaving processed data to disk... (This might take a moment)")
np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

print("Data processing and saving completed successfully!")
