"""
Visualization script for model_results.csv
Displays results as a color-coded grid with image previews.
Values are shaded by standard deviations from the mean.
"""

# ============================================================================
# === USER CONFIGURATION ===
# ============================================================================
CSV_PATH = r"model_results.csv"
IMAGES_BASE_DIR = r"."
OUTPUT_HTML = "results_visualization.html"
# ============================================================================

import pandas as pd
import numpy as np
import os
from PIL import Image
import base64
from io import BytesIO
import webbrowser

def get_color_from_zscore(z_score, reverse=False):
    """
    Get color based on z-score (standard deviations from mean).
    
    Args:
        z_score: Standard deviations from mean
        reverse: If True, reverse color scheme (green for low, red for high)
                 Used for error metrics where lower is better
    
    Color scale (normal):
    - Dark red: < -2 std (much below average)
    - Light red: -2 to -1 std
    - White: -1 to +1 std (near average)
    - Light green: +1 to +2 std
    - Dark green: > +2 std (much above average)
    
    Color scale (reversed):
    - Dark green: < -2 std (much below average - good for errors)
    - Light green: -2 to -1 std
    - White: -1 to +1 std (near average)
    - Light red: +1 to +2 std
    - Dark red: > +2 std (much above average - bad for errors)
    """
    if reverse:
        z_score = -z_score  # Flip the scale
    
    if z_score < -2:
        return "#d32f2f"  # Dark red
    elif z_score < -1:
        return "#ef5350"  # Light red
    elif z_score < -0.5:
        return "#ffcdd2"  # Very light red
    elif z_score < 0.5:
        return "#ffffff"  # White (near average)
    elif z_score < 1:
        return "#c8e6c9"  # Very light green
    elif z_score < 2:
        return "#66bb6a"  # Light green
    else:
        return "#388e3c"  # Dark green

def get_text_color(bg_color):
    """Determine if text should be white or black based on background."""
    # Convert hex to RGB
    r = int(bg_color[1:3], 16)
    g = int(bg_color[3:5], 16)
    b = int(bg_color[5:7], 16)
    
    # Calculate luminance
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    
    return "#000000" if luminance > 0.5 else "#ffffff"

def image_to_base64(image_path, size=(100, 100)):
    """Convert image to base64 for HTML embedding."""
    try:
        img = Image.open(image_path)
        img.thumbnail(size, Image.Resampling.LANCZOS)
        
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode()
    except Exception as e:
        print(f"Warning: Could not load image {image_path}: {e}")
        # Create blank placeholder
        img = Image.new('RGB', size, color=(200, 200, 200))
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode()

def find_image_path(image_name, base_dir):
    """Find the full path to an image."""
    # Try various possible locations
    search_paths = [
        os.path.join(base_dir, image_name),
        os.path.join(base_dir, "images", image_name),
        os.path.join(base_dir, "rolling_pins", image_name),
        os.path.join(base_dir, "images_to_analyze", image_name),
    ]
    
    for path in search_paths:
        if os.path.exists(path):
            return path
    
    return None

def get_column_description(col_name):
    """Get a description for each column."""
    descriptions = {
        # Meta columns
        "image_name": "Name of the analyzed image file",
        "num_samples": "Number of augmented samples generated for training",
        
        # Model intercept
        "intercept": "Base similarity score before applying any augmentations (typically ~0.98-1.0)",
        
        # Binary applied flags
        "rotate_applied": "Coefficient: Impact of applying rotation. Negative = reduces similarity",
        "hflip_applied": "Coefficient: Impact of applying horizontal flip. Negative = reduces similarity",
        "vflip_applied": "Coefficient: Impact of applying vertical flip. Negative = reduces similarity",
        "blur_applied": "Coefficient: Impact of applying blur. Negative = reduces similarity",
        "brightness_applied": "Coefficient: Impact of applying brightness adjustment. Negative = reduces similarity",
        "contrast_applied": "Coefficient: Impact of applying contrast adjustment. Negative = reduces similarity",
        "hue_sat_applied": "Coefficient: Impact of applying hue/saturation adjustment. Negative = reduces similarity",
        "gamma_applied": "Coefficient: Impact of applying gamma correction. Negative = reduces similarity",
        "affine_applied": "Coefficient: Impact of applying affine transformation (shift/scale). Negative = reduces similarity",
        "jpeg_applied": "Coefficient: Impact of applying JPEG compression. Negative = reduces similarity",
        
        # Continuous parameters
        "rotate_angle": "Coefficient: Impact per degree of rotation. Shows how rotation intensity affects similarity",
        "blur_min": "Coefficient: Impact of minimum blur radius. Higher blur = lower similarity",
        "blur_max": "Coefficient: Impact of maximum blur radius. Higher blur = lower similarity",
        "brightness_value": "Coefficient: Impact of brightness change magnitude. Shows sensitivity to brightness",
        "contrast_value": "Coefficient: Impact of contrast change magnitude. Shows sensitivity to contrast",
        "hue_shift": "Coefficient: Impact per unit of hue shift. Shows color sensitivity",
        "sat_shift": "Coefficient: Impact per unit of saturation shift. Shows color saturation sensitivity",
        "val_shift": "Coefficient: Impact per unit of value shift. Shows brightness value sensitivity",
        "gamma_min": "Coefficient: Impact of minimum gamma value. Shows gamma correction sensitivity",
        "gamma_max": "Coefficient: Impact of maximum gamma value. Shows gamma correction sensitivity",
        "affine_shift": "Coefficient: Impact of spatial shift amount. Shows position sensitivity",
        "affine_scale": "Coefficient: Impact of scale change. Shows size sensitivity",
        "jpeg_quality_min": "Coefficient: Impact of minimum JPEG quality. Lower quality = more compression artifacts",
        "jpeg_quality_max": "Coefficient: Impact of maximum JPEG quality. Shows compression tolerance",
        
        # Metrics
        "test_r2": "R² score on test set. Measures how well the model explains similarity variance (0-1, higher is better)",
        "test_mse": "Mean Squared Error on test set. Average squared prediction error (lower is better)",
        "test_mae": "Mean Absolute Error on test set. Average absolute prediction error (lower is better)",
    }
    
    return descriptions.get(col_name, "Coefficient or metric from the regression model")

def visualize_results(csv_path, images_base_dir, output_html):
    """Create HTML visualization of results."""
    print("=" * 70)
    print("RESULTS VISUALIZATION")
    print("=" * 70)
    print(f"Reading CSV: {csv_path}")
    
    # Read CSV
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} images")
    
    if len(df) == 1:
        print("⚠️  Note: Only 1 image found. Color coding will be neutral (all white) since")
        print("    z-scores require multiple samples for comparison.\n")
    else:
        print()
    
    # Separate image names from numeric columns
    image_names = df['image_name'].tolist()
    numeric_cols = df.columns[1:]  # All columns except image_name
    
    # Check if data uses min-max scaling
    use_global_distribution = False
    if 'scaled' in df.columns:
        # Check if any rows have scaling enabled
        use_global_distribution = (df['scaled'] == 'yes').any()
    
    # Columns to exclude from global distribution
    exclude_cols = {'num_samples', 'scaled', 'intercept', 'test_r2', 'test_mse', 'test_mae', 'r2', 'mse', 'mae'}
    
    # Calculate z-scores
    print("Calculating statistics...")
    z_scores = pd.DataFrame(index=df.index)  # Preserve the same index as df
    
    if use_global_distribution:
        print("  Using global distribution for scaled parameters...")
        # Collect all augmentation coefficient values across all rows and columns
        global_values = []
        param_cols = [col for col in numeric_cols if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]
        
        for col in param_cols:
            global_values.extend(df[col].values)
        
        # Calculate global mean and std
        if len(global_values) > 0:
            global_mean = np.mean(global_values)
            global_std = np.std(global_values)
        else:
            global_mean = 0
            global_std = 0
        
        # Apply global z-scores to parameter columns
        for col in numeric_cols:
            if col in param_cols and global_std > 0:
                z_scores[col] = (df[col] - global_mean) / global_std
            else:
                # For excluded columns, use column-specific z-scores or zeros
                if df[col].dtype in [np.float64, np.int64]:
                    mean = df[col].mean()
                    std = df[col].std()
                    if pd.isna(std) or std == 0 or len(df) == 1:
                        z_scores[col] = pd.Series(0, index=df.index)
                    else:
                        z_scores[col] = (df[col] - mean) / std
    else:
        # Use column-specific z-scores (original behavior)
        for col in numeric_cols:
            if df[col].dtype in [np.float64, np.int64]:
                mean = df[col].mean()
                std = df[col].std()
                # Handle case where std is 0, NaN, or we only have 1 sample
                if pd.isna(std) or std == 0 or len(df) == 1:
                    # All values are the same or only one sample - create Series of zeros
                    z_scores[col] = pd.Series(0, index=df.index)
                else:
                    z_scores[col] = (df[col] - mean) / std
    
    print("Loading images...")
    # Load images
    image_data = []
    for img_name in image_names:
        img_path = find_image_path(img_name, images_base_dir)
        if img_path:
            img_b64 = image_to_base64(img_path)
            image_data.append(img_b64)
        else:
            print(f"  Warning: Could not find {img_name}")
            # Create placeholder
            img = Image.new('RGB', (100, 100), color=(200, 200, 200))
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode()
            image_data.append(img_b64)
    
    print("\nGenerating HTML...")
    
    # Generate HTML
    html = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Model Results Visualization</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
            background: #1a1a1a;
            color: #fff;
            padding: 20px;
        }
        .container { max-width: 100%; margin: 0 auto; overflow-x: auto; }
        h1 {
            text-align: center;
            margin-bottom: 20px;
            color: #00d4ff;
        }
        .legend {
            background: #2a2a2a;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            text-align: center;
        }
        .legend-title {
            font-weight: bold;
            margin-bottom: 10px;
            color: #00d4ff;
        }
        .legend-scale {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .legend-box {
            width: 30px;
            height: 20px;
            border: 1px solid #666;
        }
        table {
            border-collapse: collapse;
            width: 100%;
            background: #2a2a2a;
            border-radius: 10px;
            overflow: hidden;
        }
        th, td {
            padding: 12px;
            text-align: center;
            border: 1px solid #444;
        }
        th {
            background: #333;
            font-weight: bold;
            position: sticky;
            top: 0;
            z-index: 100;
            color: #00d4ff;
            cursor: help;
        }
        .avg-row {
            background: #1a3a4a !important;
            border-bottom: 3px solid #00d4ff !important;
            font-weight: bold !important;
        }
        .avg-row td:first-child {
            background: #1a3a4a !important;
        }
        th .header-tooltip {
            position: relative;
        }
        th .header-tooltip:hover::after {
            content: attr(data-desc);
            position: fixed;
            bottom: 20px;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(0, 0, 0, 0.95);
            color: white;
            padding: 12px 16px;
            border-radius: 8px;
            white-space: normal;
            width: 300px;
            z-index: 99999;
            font-size: 13px;
            font-weight: normal;
            border: 2px solid #00d4ff;
            text-align: left;
            line-height: 1.5;
            box-shadow: 0 8px 16px rgba(0, 0, 0, 0.8);
            pointer-events: none;
        }
        th:first-child {
            position: sticky;
            left: 0;
            z-index: 200;
        }
        td:first-child {
            position: sticky;
            left: 0;
            background: #2a2a2a;
            z-index: 50;
        }
        td {
            position: relative;
        }
        .image-cell {
            padding: 5px;
        }
        .image-cell img {
            display: block;
            margin: 0 auto;
            border-radius: 5px;
        }
        .tooltip {
            position: relative;
            cursor: help;
        }
        .tooltip:hover::after {
            content: attr(data-tooltip);
            position: fixed;
            top: 20px;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(0, 0, 0, 0.95);
            color: white;
            padding: 10px 14px;
            border-radius: 6px;
            white-space: nowrap;
            z-index: 99999;
            font-size: 13px;
            border: 2px solid #00d4ff;
            box-shadow: 0 8px 16px rgba(0, 0, 0, 0.8);
            pointer-events: none;
        }
        .info {
            background: #2a2a2a;
            padding: 15px;
            border-radius: 10px;
            margin-top: 20px;
            font-size: 14px;
            color: #ccc;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Model Results Visualization</h1>
        
        <div class="legend">
            <div class="legend-title">Color Legend (Standard Deviations from Mean)</div>
            <div class="legend-scale">
                <div class="legend-item">
                    <div class="legend-box" style="background: #d32f2f;"></div>
                    <span>&lt; -2σ</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background: #ef5350;"></div>
                    <span>-2σ to -1σ</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background: #ffcdd2;"></div>
                    <span>-1σ to -0.5σ</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background: #ffffff;"></div>
                    <span>-0.5σ to +0.5σ</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background: #c8e6c9;"></div>
                    <span>+0.5σ to +1σ</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background: #66bb6a;"></div>
                    <span>+1σ to +2σ</span>
                </div>
                <div class="legend-item">
                    <div class="legend-box" style="background: #388e3c;"></div>
                    <span>&gt; +2σ</span>
                </div>
            </div>
            <div style="margin-top: 10px; font-size: 13px; color: #aaa;">
                Note: Error columns (MSE, MAE) use reversed colors - Green = low error (good), Red = high error (bad)<br>
                Color coding requires 2+ images for comparison. With only 1 image, all cells appear white.
            </div>
        </div>
        
        <table>
            <thead>
                <tr>
                    <th><span class="header-tooltip" data-desc="Preview of the analyzed image">Image</span></th>
"""
    
    # Add column headers with tooltips
    for col in numeric_cols:
        col_display = col.replace('_', ' ').title()
        col_desc = get_column_description(col)
        html += f'                    <th><span class="header-tooltip" data-desc="{col_desc}">{col_display}</span></th>\n'
    
    html += """                </tr>
            </thead>
            <tbody>
"""
    
    # Add average row at the top
    print("Calculating averages for summary row...")
    
    # Columns that shouldn't be colored at all
    no_color_cols = {'num_samples', 'scaled', 'intercept', 'test_r2', 'test_mse', 'test_mae', 'r2', 'mse', 'mae'}
    
    # Calculate averages for all numeric columns
    avg_values = {}
    for col in numeric_cols:
        if df[col].dtype in [np.float64, np.int64]:
            avg_values[col] = df[col].mean()
    
    # Calculate z-scores ONLY for augmentation coefficient columns
    # Exclude all no_color_cols from the distribution calculation
    coefficient_cols = [
        col for col in avg_values.keys() 
        if col not in no_color_cols
    ]
    coefficient_values = [avg_values[col] for col in coefficient_cols]
    
    if len(coefficient_values) > 0:
        coef_row_mean = np.mean(coefficient_values)
        coef_row_std = np.std(coefficient_values)
    else:
        coef_row_mean = 0
        coef_row_std = 0
    
    html += """                <tr class="avg-row">
                    <td class="image-cell" style="background: #1a3a4a; color: #00d4ff;">
                        <div style="padding: 10px; text-align: center;">
                            <div style="font-size: 14px; margin-bottom: 5px;">AVERAGE</div>
                            <div style="font-size: 11px; opacity: 0.8;">Mean across all images</div>
                        </div>
                    </td>
"""
    
    # Add average cells with color coding based on row z-score
    for col in numeric_cols:
        if col in avg_values:
            avg_val = avg_values[col]
            
            # Format value
            if isinstance(avg_val, (int, np.integer)):
                display_value = f"{avg_val:.0f}"
            else:
                display_value = f"{avg_val:.4f}"
            
            # Skip coloring for metadata and special columns (intercept, metrics)
            if col in no_color_cols:
                html += f'                    <td style="background: #2a2a2a; color: #ccc; font-weight: bold;">{display_value}</td>\n'
            else:
                # Color only augmentation coefficient columns
                if coef_row_std > 0:
                    row_z_score = (avg_val - coef_row_mean) / coef_row_std
                else:
                    row_z_score = 0
                
                # No need for reverse colors since metrics aren't colored anymore
                bg_color = get_color_from_zscore(row_z_score, reverse=False)
                text_color = get_text_color(bg_color)
                
                tooltip = f"Average: {display_value}, Row Z-score: {row_z_score:.2f}σ (relative to aug. coef. mean)"
                html += f'                    <td class="tooltip" style="background: {bg_color}; color: {text_color}; font-weight: bold;" data-tooltip="{tooltip}">{display_value}</td>\n'
        else:
            html += '                    <td style="background: #2a2a2a;">-</td>\n'
    
    html += "                </tr>\n"
    
    # Add data rows
    for idx, (img_name, img_b64) in enumerate(zip(image_names, image_data)):
        html += f"""                <tr>
                    <td class="image-cell">
                        <img src="data:image/png;base64,{img_b64}" alt="{img_name}" title="{img_name}">
                        <div style="margin-top: 5px; font-size: 11px;">{img_name}</div>
                    </td>
"""
        
        # Add data cells with color coding
        for col in numeric_cols:
            value = df.loc[idx, col]
            
            if col in z_scores.columns:
                z_score = z_scores.loc[idx, col]
                
                # Reverse color scheme for error metrics (lower is better)
                reverse_colors = col.lower() in ['test_mse', 'test_mae', 'mse', 'mae']
                bg_color = get_color_from_zscore(z_score, reverse=reverse_colors)
                text_color = get_text_color(bg_color)
                
                # Format value based on type
                if isinstance(value, (int, np.integer)):
                    display_value = f"{value}"
                elif isinstance(value, (float, np.floating)):
                    display_value = f"{value:.4f}"
                else:
                    display_value = str(value)
                
                # Format z-score for tooltip
                if pd.isna(z_score) or z_score == 0 and len(df) == 1:
                    tooltip = f"Value: {display_value}, Z-score: N/A (only 1 sample)"
                else:
                    # Indicate if using global or column-specific distribution
                    if use_global_distribution and col not in exclude_cols:
                        tooltip = f"Value: {display_value}, Z-score: {z_score:.2f}σ (global)"
                    else:
                        tooltip = f"Value: {display_value}, Z-score: {z_score:.2f}σ"
                
                html += f'                    <td class="tooltip" style="background: {bg_color}; color: {text_color};" data-tooltip="{tooltip}">{display_value}</td>\n'
            else:
                html += f'                    <td>{value}</td>\n'
        
        html += "                </tr>\n"
    
    html += """            </tbody>
        </table>
        
        <div class="info">
            <strong>How to read this table:</strong>
            <ul style="margin-top: 10px; padding-left: 20px;">
                <li><strong>Average Row (top):</strong> Shows mean value for each column across all images. Colors show how each average deviates from the row's own mean (helping identify which parameters have unusually high/low averages)</li>
                <li><strong>Image Rows:</strong> Each row represents one image analyzed</li>"""
    
    if use_global_distribution:
        html += """
                <li><strong>Global Distribution Mode:</strong> Min-max scaling detected. Parameter colors show deviation from the global mean across ALL parameters and images (making values directly comparable)</li>"""
    else:
        html += """
                <li>Colors show how far each value is from the average (mean) for that column</li>"""
    
    html += """
                <li><strong>Most columns:</strong> Red = below average, Green = above average, White = near average</li>
                <li><strong>Error columns (MSE, MAE):</strong> Colors reversed - Green = low error (good), Red = high error (bad)</li>
                <li><strong>Hover over column headers</strong> to see detailed descriptions</li>
                <li><strong>Hover over cells</strong> to see exact values and z-scores</li>
                <li>Sticky headers and first column for easy navigation</li>
            </ul>
        </div>
    </div>
</body>
</html>
"""
    
    # Write HTML file
    with open(output_html, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\n✓ Visualization saved to: {output_html}")
    print(f"  Total images: {len(df)}")
    print(f"  Total columns: {len(numeric_cols)}")
    print("\nOpening in browser...")
    
    # Open in browser
    webbrowser.open('file://' + os.path.abspath(output_html))
    
    print("\n" + "=" * 70)
    print("Visualization complete!")
    print("=" * 70)

if __name__ == "__main__":
    visualize_results(CSV_PATH, IMAGES_BASE_DIR, OUTPUT_HTML)

