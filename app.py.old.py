import cv2
import numpy as np
import streamlit as st
from scipy.cluster.hierarchy import fclusterdata

# ---------------------------------------------------------------------------
# 1. SCALE-INVARIANT GRID DETECTION (Works on any iPhone / Android resolution)
# ---------------------------------------------------------------------------
def locate_tile_grid(img):
    """
    Detects individual square puzzle tiles using resolution-relative thresholds,
    filters out decorative header icons, and infers the exact NxN grid lattice.
    """
    img_h, img_w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    _, sat_mask = cv2.threshold(saturation, 28, 255, cv2.THRESH_BINARY)
    k_size = max(3, int(round(img_w * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    tile_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h)
        if 0.80 <= aspect <= 1.25 and (0.05 * img_w <= w <= 0.19 * img_w):
            tile_boxes.append((x, y, w, h))

    if len(tile_boxes) < 16:
        raise ValueError(f"Only found {len(tile_boxes)} tiles; could not locate the board.")

    widths = np.array([b[2] for b in tile_boxes])
    heights = np.array([b[3] for b in tile_boxes])
    med_w = np.median(widths)
    med_h = np.median(heights)

    valid_tiles = [
        (x, y, w, h) for (x, y, w, h) in tile_boxes
        if 0.82 * med_w <= w <= 1.18 * med_w and 0.82 * med_h <= h <= 1.18 * med_h
    ]

    xs = sorted([x + w / 2.0 for (x, y, w, h) in valid_tiles])
    ys = sorted([y + h / 2.0 for (x, y, w, h) in valid_tiles])

    def cluster_1d(coords, step_tol):
        clusters = [[coords[0]]]
        for val in coords[1:]:
            if val - clusters[-1][-1] < step_tol:
                clusters[-1].append(val)
            else:
                clusters.append([val])
        return [np.mean(c) for c in clusters if len(c) >= 3]

    col_centers = cluster_1d(xs, med_w * 0.5)
    row_centers = cluster_1d(ys, med_h * 0.5)

    if len(col_centers) != len(row_centers):
        raise ValueError(
            f"Grid mismatch: detected {len(row_centers)} rows and {len(col_centers)} columns."
        )

    return row_centers, col_centers, med_w, med_h


# ---------------------------------------------------------------------------
# 2. TILE COLOR + PRE-PLACED CAT & 'X' RECOGNITION
# ---------------------------------------------------------------------------
def analyze_board_tiles(img, row_centers, col_centers, tile_w, tile_h):
    """
    Extracts pure background color (solid or patterned tiles) and detects
    user-placed 'X' marks and pre-placed 'Cat' sprites inside each tile.
    """
    n = len(row_centers)
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    cell_colors = np.zeros((n, n, 3), dtype=np.float32)
    fixed_cats = set()
    blocked_cells = set()

    half_w = int(tile_w * 0.36)
    half_h = int(tile_h * 0.36)

    for r, cy in enumerate(row_centers):
        for c, cx in enumerate(col_centers):
            cx_i, cy_i = int(round(cx)), int(round(cy))
            patch_lab = lab_img[cy_i - half_h:cy_i + half_h, cx_i - half_w:cx_i + half_w]
            patch_gray = gray_img[cy_i - half_h:cy_i + half_h, cx_i - half_w:cx_i + half_w]

            pixels = patch_lab.reshape(-1, 3)
            bright_cutoff = np.percentile(pixels[:, 0], 70)
            bg_pixels = pixels[pixels[:, 0] >= bright_cutoff]
            cell_colors[r, c] = np.median(bg_pixels, axis=0)

            bg_luma = np.percentile(patch_gray, 75)
            dark_mask = (bg_luma - patch_gray.astype(np.float32)) > 38
            dark_ratio = np.mean(dark_mask)

            ch, cw = patch_gray.shape
            center_dark = dark_mask[int(ch * 0.25):int(ch * 0.75), int(cw * 0.25):int(cw * 0.75)]
            center_ratio = np.mean(center_dark)

            if center_ratio > 0.24 or dark_ratio > 0.16:
                fixed_cats.add((r, c))
            elif 0.035 <= center_ratio <= 0.24:
                blocked_cells.add((r, c))

    weighted_colors = cell_colors.reshape(-1, 3).copy()
    weighted_colors[:, 0] *= 0.65
    labels = fclusterdata(weighted_colors, t=n, criterion="maxclust", method="ward")
    region_grid = (labels - 1).reshape(n, n)

    return region_grid, fixed_cats, blocked_cells


# ---------------------------------------------------------------------------
# 3. CONSTRAINED BACKTRACKING SOLVER (Respects Fixed Cats & Blocked 'X's)
# ---------------------------------------------------------------------------
def solve_meowdoku(region_grid, fixed_cats, blocked_cells):
    """Solves Meowdoku while honoring pre-placed cats and X exclusions."""
    n = len(region_grid)
    used_cols = set()
    used_regions = set()
    fixed_by_row = {}

    for r, c in fixed_cats:
        if r in fixed_by_row or c in used_cols or region_grid[r][c] in used_regions:
            return None
        for pr, pc in fixed_by_row.items():
            if abs(pr - r) <= 1 and abs(pc - c) <= 1:
                return None
        fixed_by_row[r] = c
        used_cols.add(c)
        used_regions.add(region_grid[r][c])

    cats = list(fixed_cats)

    def is_valid(r, c):
        if (r, c) in blocked_cells:
            return False
        if c in used_cols or region_grid[r][c] in used_regions:
            return False
        for pr, pc in cats:
            if abs(pr - r) <= 1 and abs(pc - c) <= 1:
                return False
        return True

    def backtrack(r):
        if r == n:
            return True
        if r in fixed_by_row:
            return backtrack(r + 1)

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

    return sorted(cats) if backtrack(0) else None


# ---------------------------------------------------------------------------
# 4. RESOLUTION-SCALED OVERLAY RENDERING
# ---------------------------------------------------------------------------
def draw_trapped_cats(img, row_centers, col_centers, tile_w, tile_h, cats, fixed_cats):
    """Draws red/green trap cages scaled dynamically to the phone's tile pixel size."""
    output = img.copy()
    box_w = int(tile_w * 0.42)
    box_h = int(tile_h * 0.42)
    stroke = max(2, int(round(tile_w * 0.04)))
    font_scale = max(0.4, tile_w / 145.0)

    for r, c in cats:
        cx = int(round(col_centers[c]))
        cy = int(round(row_centers[r]))
        x1, y1 = cx - box_w, cy - box_h
        x2, y2 = cx + box_w, cy + box_h

        color = (0, 180, 0) if (r, c) in fixed_cats else (0, 0, 255)
        badge_bg = (0, 130, 0) if (r, c) in fixed_cats else (0, 0, 200)

        cv2.rectangle(output, (x1, y1), (x2, y2), color, stroke)
        for bar_x in np.linspace(x1, x2, 5, dtype=int):
            cv2.line(output, (bar_x, y1), (bar_x, y2), color, max(1, stroke - 1))

        (tw, th), _ = cv2.getTextSize("CAT", cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(
            output,
            (cx - tw // 2 - 4, cy - th // 2 - 4),
            (cx + tw // 2 + 4, cy + th // 2 + 4),
            badge_bg,
            -1,
        )
        cv2.putText(
            output, "CAT", (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2
        )

    return output


# ---------------------------------------------------------------------------
# 5. STREAMLIT DRAG-AND-DROP UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Meowdoku Solver", page_icon="🐱", layout="centered")
st.title("🐱 Meowdoku Visual Solver")
st.write("Drag and drop any iPhone or Android Meowdoku screenshot to trap all the cats.")

uploaded_file = st.file_uploader(
    "Drop your Meowdoku screenshot here",
    type=["png", "jpg", "jpeg", "webp"]
)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Could not decode the uploaded image.")
    else:
        try:
            with st.spinner("Analyzing grid, tile colors, and existing marks..."):
                row_centers, col_centers, tile_w, tile_h = locate_tile_grid(img)
                region_grid, fixed_cats, blocked_cells = analyze_board_tiles(
                    img, row_centers, col_centers, tile_w, tile_h
                )
                cats = solve_meowdoku(region_grid, fixed_cats, blocked_cells)

            if not cats:
                st.error(
                    "No valid solution found. If you placed an incorrect 'X' or Cat in-game, "
                    "clear mistakes or upload a cleaner screenshot."
                )
            else:
                solved_img = draw_trapped_cats(
                    img, row_centers, col_centers, tile_w, tile_h, cats, fixed_cats
                )
                solved_rgb = cv2.cvtColor(solved_img, cv2.COLOR_BGR2RGB)

                st.success(
                    f"Solved {len(row_centers)}x{len(col_centers)} board! "
                    f"(Locked {len(fixed_cats)} pre-placed cats, respected {len(blocked_cells)} 'X' marks)"
                )
                st.image(solved_rgb, caption="Trapped Cats Solution", use_container_width=True)

                _, buffer = cv2.imencode(".png", solved_img)
                st.download_button(
                    label="⬇️ Download Solved Image",
                    data=buffer.tobytes(),
                    file_name="meowdoku_solved.png",
                    mime="image/png",
                )
        except Exception as e:
            st.error(f"Error processing screenshot: {e}")