
"""
Given an image path or folder, generates augmentations then trains a regression model using the cosine similarity score versus the original image from the CLIP embedding.
"""

# Set to a single image path OR a folder path to process all images in that folder
BASE_IMAGE_PATH = r"images_to_analyze"
NUM_AUGMENTATIONS = 1000
OUTPUT_CSV = r"model_results.csv"

# Toggle min-max scaling for parameter features (makes coefficients comparable)
USE_MIN_MAX_SCALING = True  # True = scale parameters by their max values (0-1 range)
                            # False = keep raw values (per-unit interpretation)


import albumentations as A
import cv2
import os
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import csv
from visualize_results import visualize_results, CSV_PATH, IMAGES_BASE_DIR, OUTPUT_HTML

# ============================================================================
# Augmentation Parameter Ranges (Centralized)
# ============================================================================
# SAMPLING_MIN/MAX: Ranges used for random generation in create_augmentation_set()
# PHYSICAL_MAX: True physical maximums used for min-max scaling when USE_MIN_MAX_SCALING=True
# ============================================================================

# Sampling ranges for random augmentation generation
SAMPLING_MIN = {
    "rotate_angle": 5,            # Minimum rotation in degrees
    "blur_min": 3,                # Minimum minimum blur radius
    "blur_max": 6,                # Minimum maximum blur radius
    "brightness_value": 0.1,      # Minimum brightness adjustment
    "contrast_value": 0.1,        # Minimum contrast adjustment
    "hue": 5,                     # Minimum hue shift
    "sat": 10,                    # Minimum saturation shift
    "val": 5,                     # Minimum value shift
    "gamma_min": 70,              # Minimum minimum gamma
    "gamma_max": 110,             # Minimum maximum gamma
    "affine_shift": 0.05,         # Minimum translation shift (as fraction)
    "affine_scale": 0.15,         # Minimum scale change (as fraction)
    "jpeg_min": 20,               # Minimum minimum JPEG quality
    "jpeg_max": 60,               # Minimum maximum JPEG quality
}

SAMPLING_MAX = {
    "rotate_angle": 45,           # Maximum rotation sampled (degrees)
    "blur_min": 5,                # Maximum minimum blur radius sampled
    "blur_max": 8,                # Maximum maximum blur radius sampled
    "brightness_value": 0.3,      # Maximum brightness adjustment sampled
    "contrast_value": 0.3,        # Maximum contrast adjustment sampled
    "hue": 20,                    # Maximum hue shift sampled
    "sat": 30,                    # Maximum saturation shift sampled
    "val": 20,                    # Maximum value shift sampled
    "gamma_min": 90,              # Maximum minimum gamma sampled
    "gamma_max": 130,             # Maximum maximum gamma sampled
    "affine_shift": 0.15,         # Maximum translation shift sampled
    "affine_scale": 0.25,         # Maximum scale change sampled
    "jpeg_min": 40,               # Maximum minimum JPEG quality sampled
    "jpeg_max": 80,               # Maximum maximum JPEG quality sampled
}

# Physical maximums for proper min-max scaling (0-1 normalization)
PHYSICAL_MAX = {
    "rotate_angle": 180.0,        # Full rotation range (degrees)
    "blur_min": 50.0,             # Reasonable blur upper limit
    "blur_max": 50.0,             # Reasonable blur upper limit
    "brightness_value": 1.0,      # Albumentations brightness range
    "contrast_value": 1.0,        # Albumentations contrast range
    "hue": 180.0,                 # Full hue shift range (degrees)
    "sat": 100.0,                 # Full saturation range
    "val": 100.0,                 # Full value range
    "gamma_min": 200.0,           # Reasonable gamma range
    "gamma_max": 200.0,           # Reasonable gamma range
    "affine_shift": 1.0,          # 100% shift (moves off screen)
    "affine_scale": 1.0,          # 100% scale change
    "jpeg_min": 100.0,            # JPEG quality scale 0-100
    "jpeg_max": 100.0,            # JPEG quality scale 0-100
}

def print_header():
    """Print pipeline header."""
    print("=" * 70)
    print("UNIFIED AUGMENTATION SIMILARITY PIPELINE")
    print("=" * 70)
    
    if os.path.isdir(BASE_IMAGE_PATH):
        print(f"Mode: Batch processing (folder)")
        print(f"Folder: {BASE_IMAGE_PATH}")
    else:
        print(f"Mode: Single image")
        print(f"Image: {BASE_IMAGE_PATH}")
    
    print(f"Augmentations per image: {NUM_AUGMENTATIONS}")
    print(f"Min-Max Scaling: {'ON (coefficients comparable)' if USE_MIN_MAX_SCALING else 'OFF (per-unit interpretation)'}")
    print(f"Output CSV: {OUTPUT_CSV}")
    print()

def load_clip_model():
    """Load CLIP model for computing embeddings."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16", use_fast=True)
    print("✓ CLIP model loaded\n")
    
    return model, processor, device

def get_image_embedding(image, model, processor, device):
    """Get CLIP embedding for an image."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().cpu().numpy()

def compute_cosine_similarity(emb1, emb2):
    """Compute cosine similarity between two normalized embeddings."""
    # Embeddings are already normalized (norm=1), so just dot product
    return float(np.dot(emb1, emb2))

def create_augmentation_set():
    """Create augmentation set with randomized parameters using centralized sampling ranges."""
    # Randomize all parameters for each augmentation using SAMPLING_MIN and SAMPLING_MAX
    rotate_angle = np.random.randint(SAMPLING_MIN["rotate_angle"], SAMPLING_MAX["rotate_angle"] + 1)
    blur_min = np.random.randint(SAMPLING_MIN["blur_min"], SAMPLING_MAX["blur_min"] + 1)
    blur_max = np.random.randint(SAMPLING_MIN["blur_max"], SAMPLING_MAX["blur_max"] + 1)
    brightness_val = np.random.uniform(SAMPLING_MIN["brightness_value"], SAMPLING_MAX["brightness_value"])
    contrast_val = np.random.uniform(SAMPLING_MIN["contrast_value"], SAMPLING_MAX["contrast_value"])
    hue_val = np.random.randint(SAMPLING_MIN["hue"], SAMPLING_MAX["hue"] + 1)
    sat_val = np.random.randint(SAMPLING_MIN["sat"], SAMPLING_MAX["sat"] + 1)
    val_val = np.random.randint(SAMPLING_MIN["val"], SAMPLING_MAX["val"] + 1)
    gamma_min = np.random.randint(SAMPLING_MIN["gamma_min"], SAMPLING_MAX["gamma_min"] + 1)
    gamma_max = np.random.randint(SAMPLING_MIN["gamma_max"], SAMPLING_MAX["gamma_max"] + 1)
    affine_shift = np.random.uniform(SAMPLING_MIN["affine_shift"], SAMPLING_MAX["affine_shift"])
    affine_scale = np.random.uniform(SAMPLING_MIN["affine_scale"], SAMPLING_MAX["affine_scale"])
    jpeg_min = np.random.randint(SAMPLING_MIN["jpeg_min"], SAMPLING_MAX["jpeg_min"] + 1)
    jpeg_max = np.random.randint(SAMPLING_MIN["jpeg_max"], SAMPLING_MAX["jpeg_max"] + 1)
    
    return [
        ("rotate", {"angle": rotate_angle}, A.Rotate(limit=rotate_angle, p=1.0)),
        ("hflip", {}, A.HorizontalFlip(p=1.0)),
        ("vflip", {}, A.VerticalFlip(p=1.0)),
        ("blur", {"min": blur_min, "max": blur_max}, A.Blur(blur_limit=(blur_min, blur_max), p=1.0)),
        ("brightness", {"value": brightness_val}, A.RandomBrightnessContrast(brightness_limit=brightness_val, contrast_limit=0, p=1.0)),
        ("contrast", {"value": contrast_val}, A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=contrast_val, p=1.0)),
        ("hue_sat", {"hue": hue_val, "sat": sat_val, "val": val_val}, A.HueSaturationValue(hue_shift_limit=hue_val, sat_shift_limit=sat_val, val_shift_limit=val_val, p=1.0)),
        ("gamma", {"min": gamma_min, "max": gamma_max}, A.RandomGamma(gamma_limit=(gamma_min, gamma_max), p=1.0)),
        ("affine", {"shift": affine_shift, "scale": affine_scale}, A.Affine(translate_percent=(affine_shift, affine_shift), scale=(1.0 - affine_scale, 1.0 + affine_scale), p=1.0)),
        ("jpeg", {"quality_min": jpeg_min, "quality_max": jpeg_max}, A.ImageCompression(quality_range=(jpeg_min, jpeg_max), p=1.0)),
    ]

def augmentation_to_features(applied_augmentations, use_scaling=False):
    """
    Convert augmentations to 24-feature vector.
    Features: 10 binary flags + 14 continuous parameters
    
    Args:
        applied_augmentations: List of (name, params, transform) tuples
        use_scaling: If True, scale continuous parameters by their physical max values (0-1 range)
    """
    features = np.zeros(24)
    
    flag_mapping = {
        "rotate": 0, "hflip": 1, "vflip": 2, "blur": 3, "brightness": 4,
        "contrast": 5, "hue_sat": 6, "gamma": 7, "affine": 8, "jpeg": 9
    }
    
    for name, params, _ in applied_augmentations:
        if name in flag_mapping:
            features[flag_mapping[name]] = 1
            
            if name == "rotate":
                features[10] = params["angle"] / PHYSICAL_MAX["rotate_angle"] if use_scaling else params["angle"]
            elif name == "blur":
                features[11] = params["min"] / PHYSICAL_MAX["blur_min"] if use_scaling else params["min"]
                features[12] = params["max"] / PHYSICAL_MAX["blur_max"] if use_scaling else params["max"]
            elif name == "brightness":
                features[13] = params["value"] / PHYSICAL_MAX["brightness_value"] if use_scaling else params["value"]
            elif name == "contrast":
                features[14] = params["value"] / PHYSICAL_MAX["contrast_value"] if use_scaling else params["value"]
            elif name == "hue_sat":
                features[15] = params["hue"] / PHYSICAL_MAX["hue"] if use_scaling else params["hue"]
                features[16] = params["sat"] / PHYSICAL_MAX["sat"] if use_scaling else params["sat"]
                features[17] = params["val"] / PHYSICAL_MAX["val"] if use_scaling else params["val"]
            elif name == "gamma":
                features[18] = params["min"] / PHYSICAL_MAX["gamma_min"] if use_scaling else params["min"]
                features[19] = params["max"] / PHYSICAL_MAX["gamma_max"] if use_scaling else params["max"]
            elif name == "affine":
                features[20] = params["shift"] / PHYSICAL_MAX["affine_shift"] if use_scaling else params["shift"]
                features[21] = params["scale"] / PHYSICAL_MAX["affine_scale"] if use_scaling else params["scale"]
            elif name == "jpeg":
                features[22] = params["quality_min"] / PHYSICAL_MAX["jpeg_min"] if use_scaling else params["quality_min"]
                features[23] = params["quality_max"] / PHYSICAL_MAX["jpeg_max"] if use_scaling else params["quality_max"]
    
    return features

def generate_dataset(base_image_path, num_samples, model, processor, device):
    """Generate augmented dataset with similarities."""
    print("[1/4] Loading base image and computing original embedding...")
    
    # Load base image
    base_image_cv2 = cv2.imread(base_image_path)
    if base_image_cv2 is None:
        raise FileNotFoundError(f"Could not load image: {base_image_path}")
    
    base_image_pil = Image.open(base_image_path).convert("RGB")
    
    # Get original embedding
    original_embedding = get_image_embedding(base_image_pil, model, processor, device)
    print("✓ Original embedding computed\n")
    
    # Generate augmented samples
    print("[2/4] Generating augmented dataset...")
    X = []
    y = []
    
    for i in range(num_samples):
        # Create and apply augmentations
        all_augmentations = create_augmentation_set()
        n_transforms = np.random.randint(2, 5)
        indices = np.random.choice(len(all_augmentations), size=n_transforms, replace=False)
        selected_augmentations = [all_augmentations[idx] for idx in indices]
        np.random.shuffle(selected_augmentations)
        
        transforms = [aug[2] for aug in selected_augmentations]
        tfm = A.Compose(transforms)
        augmented_image = tfm(image=base_image_cv2)["image"]
        
        # Get embedding and similarity
        augmented_embedding = get_image_embedding(augmented_image, model, processor, device)
        similarity = compute_cosine_similarity(original_embedding, augmented_embedding)
        
        # Convert to features (with optional scaling)
        features = augmentation_to_features(selected_augmentations, use_scaling=USE_MIN_MAX_SCALING)
        
        X.append(features)
        y.append(similarity)
        
        # Progress update
        if (i + 1) % 1000 == 0:
            print(f"Progress: {i + 1}/{num_samples} ({(i + 1) / num_samples * 100:.0f}%)")
    
    print(f"✓ Generated {num_samples} augmented samples\n")
    
    return np.array(X), np.array(y)

def train_model(X, y):
    """Train linear regression model."""
    print("[3/4] Training linear regression model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # Train model (no feature scaling - keep coefficients interpretable)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    print("✓ Model trained")
    print(f"  - Train R²: {train_r2:.4f}")
    print(f"  - Test R²: {test_r2:.4f}")
    print(f"  - Test MSE: {test_mse:.6f}")
    print(f"  - Test MAE: {test_mae:.6f}\n")
    
    return model, test_r2, test_mse, test_mae

def save_results(model, test_r2, test_mse, test_mae, base_image_path, output_csv, num_samples, use_scaling):
    """Save coefficients to CSV."""
    print("[4/4] Extracting and saving coefficients...")
    
    # Feature names
    feature_names = [
        "rotate_applied", "hflip_applied", "vflip_applied", "blur_applied", 
        "brightness_applied", "contrast_applied", "hue_sat_applied", 
        "gamma_applied", "affine_applied", "jpeg_applied",
        "rotate_angle", "blur_min", "blur_max", "brightness_value", 
        "contrast_value", "hue_shift", "sat_shift", "val_shift", 
        "gamma_min", "gamma_max", "affine_shift", "affine_scale", 
        "jpeg_quality_min", "jpeg_quality_max"
    ]
    
    # Get image name
    image_name = os.path.basename(base_image_path)
    
    # Write to CSV - 1 row per image with all features as columns
    # Check if file exists to decide whether to write header
    file_exists = os.path.exists(output_csv)
    
    with open(output_csv, 'a', newline='') as f:
        writer = csv.writer(f)
        
        # Write header only if file doesn't exist
        if not file_exists:
            header = ["image_name", "num_samples", "scaled", "intercept"] + feature_names + ["test_r2", "test_mse", "test_mae"]
            writer.writerow(header)
        
        # Append row with all data
        row = [
            image_name,
            num_samples,
            "yes" if use_scaling else "no",
            f"{model.intercept_:.6f}"
        ] + [f"{coef:.6f}" for coef in model.coef_] + [
            f"{test_r2:.6f}",
            f"{test_mse:.6f}",
            f"{test_mae:.6f}"
        ]
        writer.writerow(row)
    
    print(f"✓ Results saved to: {output_csv}\n")
    
    return feature_names, model.coef_

def print_top_features(feature_names, coefficients):
    """Print top 5 most impactful features."""
    print("=" * 70)
    print("TOP 5 MOST IMPACTFUL FEATURES:")
    print("=" * 70)
    
    if USE_MIN_MAX_SCALING:
        print("(Coefficients show impact when parameter is at maximum value)\n")
    else:
        print("(Coefficients show impact per unit change in parameter)\n")
    
    # Sort by absolute value
    sorted_indices = np.argsort(np.abs(coefficients))[::-1]
    
    for i, idx in enumerate(sorted_indices[:5], 1):
        coef = coefficients[idx]
        name = feature_names[idx]
        effect = "decreases similarity" if coef < 0 else "increases similarity"
        print(f"{i}. {name}: {coef:.6f} ({effect})")
    
    print("\nPipeline complete!")
    print("=" * 70)

def process_single_image(image_path, model, processor, device):
    """Process a single image through the pipeline."""
    print("\n" + "=" * 70)
    print(f"Processing: {os.path.basename(image_path)}")
    print("=" * 70)
    
    try:
        # Generate dataset
        X, y = generate_dataset(image_path, NUM_AUGMENTATIONS, model, processor, device)
        
        # Train model
        regression_model, test_r2, test_mse, test_mae = train_model(X, y)
        
        # Save results
        feature_names, coefficients = save_results(
            regression_model, test_r2, test_mse, test_mae, 
            image_path, OUTPUT_CSV, NUM_AUGMENTATIONS, USE_MIN_MAX_SCALING
        )
        
        # Print top features
        print_top_features(feature_names, coefficients)
        
        return True
    except Exception as e:
        print(f"❌ Error processing {os.path.basename(image_path)}: {e}")
        return False

def get_image_files(path):
    """Get list of image files from path (single file or directory)."""
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
    
    if os.path.isfile(path):
        # Single file
        return [path]
    elif os.path.isdir(path):
        # Directory - get all image files
        image_files = []
        for filename in sorted(os.listdir(path)):
            file_path = os.path.join(path, filename)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(filename)
                if ext.lower() in valid_extensions:
                    image_files.append(file_path)
        return image_files
    else:
        raise FileNotFoundError(f"Path does not exist: {path}")

def main():
    """Main pipeline execution."""
    # Set random seed
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Print header
    print_header()
    
    # Get list of images to process
    try:
        image_paths = get_image_files(BASE_IMAGE_PATH)
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return
    
    if not image_paths:
        print(f"❌ No image files found in: {BASE_IMAGE_PATH}")
        return
    
    print(f"Found {len(image_paths)} image(s) in source")
    if len(image_paths) > 1:
        print("Images:")
        for i, path in enumerate(image_paths, 1):
            print(f"  {i}. {os.path.basename(path)}")
    print()

    # Determine already-processed images from existing CSV (if any)
    processed_images = set()
    if os.path.exists(OUTPUT_CSV):
        try:
            with open(OUTPUT_CSV, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get("image_name")
                    if name:
                        processed_images.add(name)
        except Exception as e:
            print(f"⚠️  Could not read existing results CSV for skipping logic: {e}")

    # Filter out images that already have results
    if processed_images:
        to_process = [
            p for p in image_paths
            if os.path.basename(p) not in processed_images
        ]
        skipped = len(image_paths) - len(to_process)
        if skipped > 0:
            print(f"Skipping {skipped} image(s) already present in {OUTPUT_CSV}")
    else:
        to_process = image_paths

    if not to_process:
        print("All images in source have already been processed; nothing new to run.\n")
        # Still run visualization so user can see current results
        try:
            print("Launching results visualization...")
            visualize_results(CSV_PATH, IMAGES_BASE_DIR, OUTPUT_HTML)
        except Exception as e:
            print(f"⚠️  Visualization step failed: {e}")
        return
    
    # Load CLIP model once
    model, processor, device = load_clip_model()
    
    # Process each image
    successful = 0
    failed = 0
    
    for image_path in to_process:
        if process_single_image(image_path, model, processor, device):
            successful += 1
        else:
            failed += 1
    
    # Final summary
    print("\n" + "=" * 70)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 70)
    print(f"✓ Successfully processed: {successful}")
    if failed > 0:
        print(f"❌ Failed: {failed}")
    print(f"Results saved to: {OUTPUT_CSV}")
    print("=" * 70)

    # Run visualization script at the end of the pipeline
    try:
        print("\nLaunching results visualization...")
        visualize_results(CSV_PATH, IMAGES_BASE_DIR, OUTPUT_HTML)
    except Exception as e:
        print(f"⚠️  Visualization step failed: {e}")

if __name__ == "__main__":
    main()

