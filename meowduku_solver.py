import cv2
import numpy as np
from scipy.cluster.hierarchy import fclusterdata

def locate_tile_grid(img):
    """
    Detects individual square puzzle tiles on the board, filters out the decorative
    cat-head icons above the board, and infers the exact NxN grid coordinates.
    """
    img_h, img_w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    # Isolate colored tiles from the light cream background
    _, sat_mask = cv2.threshold(saturation, 28, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter for square-ish tile contours (ignores wide banners and small UI icons)
    tile_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h)
        # Puzzle tiles are square-ish and span roughly 6% to 18% of screen width
        if 0.80 <= aspect <= 1.25 and (0.055 * img_w <= w <= 0.18 * img_w):
            tile_boxes.append((x, y, w, h))

    if len(tile_boxes) < 16:
        raise ValueError(f"Only found {len(tile_boxes)} tiles; could not locate board.")

    # Find the median tile width/height (filters out any outlier cat-head icons)
    widths = np.array([b[2] for b in tile_boxes])
    heights = np.array([b[3] for b in tile_boxes])
    med_w = np.median(widths)
    med_h = np.median(heights)

    valid_tiles = [
        (x, y, w, h) for (x, y, w, h) in tile_boxes
        if 0.82 * med_w <= w <= 1.18 * med_w and 0.82 * med_h <= h <= 1.18 * med_h
    ]

    # Cluster tile centers along X and Y axes to find exact grid columns & rows
    xs = sorted([x + w / 2.0 for (x, y, w, h) in valid_tiles])
    ys = sorted([y + h / 2.0 for (x, y, w, h) in valid_tiles])

    def cluster_1d(coords, step_tol):
        clusters = [[coords[0]]]
        for val in coords[1:]:
            if val - clusters[-1][-1] < step_tol:
                clusters[-1].append(val)
            else:
                clusters.append([val])
        # Keep only clusters with at least 3 tiles (drops the single row of cat heads)
        return [np.mean(c) for c in clusters if len(c) >= 3]

    col_centers = cluster_1d(xs, med_w * 0.5)
    row_centers = cluster_1d(ys, med_h * 0.5)

    if len(col_centers) != len(row_centers):
        raise ValueError(
            f"Grid mismatch: detected {len(row_centers)} rows and {len(col_centers)} cols."
        )

    grid_size = len(row_centers)
    print(f"[1/4] Detected exact {grid_size}x{grid_size} tile lattice!")
    return row_centers, col_centers, med_w, med_h

def extract_tile_colors(img, row_centers, col_centers, tile_w, tile_h):
    """
    Extracts the pure background pastel color of each tile by taking the 80th
    percentile brightness pixels (ignoring the darker watermark patterns).
    """
    n = len(row_centers)
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    cell_colors = np.zeros((n, n, 3), dtype=np.float32)

    half_w = int(tile_w * 0.34)
    half_h = int(tile_h * 0.34)

    for r, cy in enumerate(row_centers):
        for c, cx in enumerate(col_centers):
            cx_i, cy_i = int(round(cx)), int(round(cy))
            patch = lab_img[cy_i - half_h:cy_i + half_h, cx_i - half_w:cx_i + half_w]
            pixels = patch.reshape(-1, 3)

            # Sort by L (lightness) and take the top 30% brightest pixels in the tile
            # This completely strips out the darker paw/wave/fishbone watermarks!
            bright_cutoff = np.percentile(pixels[:, 0], 70)
            bg_pixels = pixels[pixels[:, 0] >= bright_cutoff]
            cell_colors[r, c] = np.median(bg_pixels, axis=0)

    # Hierarchical clustering in LAB space with slight L-channel downweighting
    # so hue/chroma differences dominate over minor brightness variations
    weighted_colors = cell_colors.reshape(-1, 3).copy()
    weighted_colors[:, 0] *= 0.65

    labels = fclusterdata(weighted_colors, t=n, criterion="maxclust", method="ward")
    print(f"[2/4] Grouped all {n*n} tiles into {n} color regions")
    return (labels - 1).reshape(n, n)

def solve_meowdoku(region_grid):
    """Solves the puzzle using backtracking."""
    n = len(region_grid)
    used_cols = set()
    used_regions = set()
    cats = []

    def is_valid(r, c):
        if c in used_cols or region_grid[r][c] in used_regions:
            return False
        for pr, pc in cats:
            if abs(pr - r) <= 1 and abs(pc - c) <= 1:
                return False
        return True

    def backtrack(r):
        if r == n:
            return True
        for c in range(n):
            if is_valid(r, c):
                used_cols.add(c)
                used_regions.add(region_grid[r][c])
                cats.append((r, c))

                if backtrack(r + 1):
                    return True

                cats.pop()
                used_regions.remove(region_grid[r][c])
                used_cols.remove(c)
        return False

    return cats if backtrack(0) else None

def draw_trapped_cats(img, row_centers, col_centers, tile_w, tile_h, cats):
    """Draws red trap cages directly centered on each solved tile."""
    output = img.copy()
    box_w = int(tile_w * 0.42)
    box_h = int(tile_h * 0.42)

    for r, c in cats:
        cx = int(round(col_centers[c]))
        cy = int(round(row_centers[r]))
        x1, y1 = cx - box_w, cy - box_h
        x2, y2 = cx + box_w, cy + box_h

        # Draw red trap frame and vertical bars
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 3)
        for bar_x in np.linspace(x1, x2, 5, dtype=int):
            cv2.line(output, (bar_x, y1), (bar_x, y2), (0, 0, 255), 2)

        # Draw crisp badge for CAT label
        cv2.rectangle(output, (cx - 22, cy - 11), (cx + 22, cy + 11), (0, 0, 200), -1)
        cv2.putText(output, "CAT", (cx - 19, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return output

def main(input_path, output_path):
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {input_path}")

    row_centers, col_centers, tile_w, tile_h = locate_tile_grid(img)
    region_grid = extract_tile_colors(img, row_centers, col_centers, tile_w, tile_h)

    cats = solve_meowdoku(region_grid)
    if not cats:
        raise ValueError("No valid solution found. Check tile lighting or pre-placed icons.")

    print("[3/4] Solved positions (1-indexed):", [(r + 1, c + 1) for r, c in cats])
    result_img = draw_trapped_cats(img, row_centers, col_centers, tile_w, tile_h, cats)
    cv2.imwrite(output_path, result_img)
    print(f"[4/4] Saved trapped cats image to {output_path}")

if __name__ == "__main__":
    main(input_path="mobile_screenshot.png", output_path="meowdoku_solved.png")
