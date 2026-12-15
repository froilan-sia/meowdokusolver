import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.cluster import AgglomerativeClustering

st.set_page_config(page_title="Meowdoku Solver", page_icon="🐱", layout="wide")


# ---------------------------------------------------------
# 1. COMPUTER VISION: BOARD, COLORS, X-MARKS & CATS
# ---------------------------------------------------------
def parse_screenshot(bgr_img, warp_size=800):
    img_h, img_w = bgr_img.shape[:2]

    # Step A: Locate the main square board via HSV saturation or non-white mask
    hsv_full = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    _, sat_mask = cv2.threshold(hsv_full[:, :, 1], 30, 255, cv2.THRESH_BINARY)
    # Dilate slightly so the individual tiles merge into one solid square board blob
    board_blob = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(board_blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    board_rect = None
    best_area = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > img_w * 0.55 and 0.85 < (w / float(h)) < 1.18:
            if w * h > best_area:
                best_area = w * h
                board_rect = (x, y, x + w, y + h)

    if board_rect is None:
        raise ValueError("Could not locate the main square game board in the screenshot.")

    x_min, y_min, x_max, y_max = board_rect
    roi_w = x_max - x_min

    # Step B: Detect individual tiles inside the board using HSV saturation
    board_roi = bgr_img[y_min:y_max, x_min:x_max]
    hsv_roi = cv2.cvtColor(board_roi, cv2.COLOR_BGR2HSV)
    _, tile_mask = cv2.threshold(hsv_roi[:, :, 1], 35, 255, cv2.THRESH_BINARY)
    tile_contours, _ = cv2.findContours(tile_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    tile_widths = []
    for cnt in tile_contours:
        tx, ty, tw, th = cv2.boundingRect(cnt)
        if roi_w * 0.06 < tw < roi_w * 0.22 and 0.80 < (tw / float(th)) < 1.25:
            tile_widths.append(tw)

    if len(tile_widths) < 9:
        raise ValueError("Could not detect enough individual tiles inside the board.")

    med_tw = np.median(tile_widths)
    n = int(round(roi_w / (med_tw * 1.085)))

    # Step C: Perspective warp the board into a clean 800x800 square
    src_pts = np.array(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [[0.0, 0.0], [warp_size, 0.0], [warp_size, warp_size], [0.0, warp_size]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(bgr_img, M, (warp_size, warp_size))

    lab_board = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    gray_board = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    cell_size = warp_size / n

    rim_lab_features = []
    rim_rgb_colors = []
    preset_cats = []
    blocked_cells = set()

    for r in range(n):
        for c in range(n):
            y1, x1 = int(r * cell_size), int(c * cell_size)
            y2, x2 = int((r + 1) * cell_size), int((c + 1) * cell_size)

            cell_lab = lab_board[y1:y2, x1:x2]
            cell_bgr = warped[y1:y2, x1:x2]
            cell_gray = gray_board[y1:y2, x1:x2]
            ch, cw = cell_lab.shape[:2]

            # Sample 4 corner rim patches using 75th-percentile lightness (L)
            # so darker tile watermarks (waves/paws/bones) don't distort pastel colors
            patches_lab = [
                cell_lab[int(ch * 0.12):int(ch * 0.24), int(cw * 0.12):int(cw * 0.24)],
                cell_lab[int(ch * 0.12):int(ch * 0.24), int(cw * 0.76):int(cw * 0.88)],
                cell_lab[int(ch * 0.76):int(ch * 0.88), int(cw * 0.12):int(cw * 0.24)],
                cell_lab[int(ch * 0.76):int(ch * 0.88), int(cw * 0.76):int(cw * 0.88)],
            ]
            patches_bgr = [
                cell_bgr[int(ch * 0.12):int(ch * 0.24), int(cw * 0.12):int(cw * 0.24)],
                cell_bgr[int(ch * 0.12):int(ch * 0.24), int(cw * 0.76):int(cw * 0.88)],
                cell_bgr[int(ch * 0.76):int(ch * 0.88), int(cw * 0.12):int(cw * 0.24)],
                cell_bgr[int(ch * 0.76):int(ch * 0.88), int(cw * 0.76):int(cw * 0.88)],
            ]
            all_lab = np.vstack([p.reshape(-1, 3) for p in patches_lab])
            all_bgr = np.vstack([p.reshape(-1, 3) for p in patches_bgr])

            # Keep the brightest 50% of corner pixels (pure tile base color, watermark-free)
            bright_mask = all_lab[:, 0] >= np.percentile(all_lab[:, 0], 50)
            rim_lab_features.append(np.median(all_lab[bright_mask], axis=0))

            bgr_med = np.median(all_bgr[bright_mask], axis=0)
            rim_rgb_colors.append((int(bgr_med[2]), int(bgr_med[1]), int(bgr_med[0])))

            # Inspect center of tile for pre-placed Cats vs. user-placed white X marks
            center_gray = cell_gray[int(ch * 0.25):int(ch * 0.75), int(cw * 0.25):int(cw * 0.75)]
            has_black = np.mean(center_gray < 65) > 0.04
            has_white = np.mean(center_gray > 240) > 0.04

            if has_black and has_white:
                preset_cats.append((r, c))
            elif has_white and not has_black:
                blocked_cells.add((r, c))

    # Ward linkage cleanly separates close pastel shades (e.g., light pink vs. lilac)
    clustering = AgglomerativeClustering(
        n_clusters=n, metric="euclidean", linkage="ward"
    )
    labels = clustering.fit_predict(np.array(rim_lab_features))
    regions = labels.reshape((n, n))

    region_palette = {}
    for reg_id in range(n):
        idxs = [i for i, lbl in enumerate(labels) if lbl == reg_id]
        avg_rgb = np.mean([rim_rgb_colors[i] for i in idxs], axis=0).astype(int)
        region_palette[reg_id] = tuple(avg_rgb)

    return n, regions, region_palette, preset_cats, blocked_cells


# ---------------------------------------------------------
# 2. PANDAS EXACT PROBABILITY SOLVER
# ---------------------------------------------------------
def solve_with_pandas_probs(regions, preset_cats, blocked_cells=None):
    if blocked_cells is None:
        blocked_cells = set()

    n = regions.shape[0]
    colors_df = pd.DataFrame(regions)

    preset_by_row = {r: c for r, c in preset_cats}
    if len(preset_by_row) != len(preset_cats):
        raise ValueError("Invalid preset cats detected: two cats in the same row.")

    valid_boards = []

    def backtrack(row, placed_cats, used_cols, used_regions):
        if row == n:
            flat_board = [
                1 if (r, c) in placed_cats else 0
                for r in range(n)
                for c in range(n)
            ]
            valid_boards.append(flat_board)
            return

        candidate_cols = [preset_by_row[row]] if row in preset_by_row else range(n)

        for col in candidate_cols:
            if (row, col) in blocked_cells and (row, col) not in preset_cats:
                continue

            reg = int(regions[row, col])

            if col in used_cols or reg in used_regions:
                continue

            if any(abs(r - row) <= 1 and abs(c - col) <= 1 for r, c in placed_cats):
                continue

            placed_cats.add((row, col))
            used_cols.add(col)
            used_regions.add(reg)

            backtrack(row + 1, placed_cats, used_cols, used_regions)

            placed_cats.remove((row, col))
            used_cols.remove(col)
            used_regions.remove(reg)

    backtrack(0, set(), set(), set())

    if not valid_boards:
        raise ValueError(
            "No valid solution found! Check if the screenshot cropped cleanly or if a color region merged."
        )

    cols = pd.MultiIndex.from_product([range(n), range(n)], names=["row", "col"])
    solutions_df = pd.DataFrame(valid_boards, columns=cols)

    prob_df = solutions_df.mean().unstack(level="col")
    return prob_df, colors_df, len(valid_boards)


# ---------------------------------------------------------
# 3. BOARD RENDERER (COLOR GRID + PROBABILITIES / CATS)
# ---------------------------------------------------------
def render_solved_board(regions, region_palette, prob_df, preset_cats, blocked_cells, cell_px=80):
    n = regions.shape[0]
    img = Image.new("RGB", (n * cell_px, n * cell_px), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    for r in range(n):
        for c in range(n):
            x1, y1 = c * cell_px, r * cell_px
            x2, y2 = x1 + cell_px, y1 + cell_px
            bg_color = region_palette[int(regions[r, c])]
            draw.rectangle([x1 + 2, y1 + 2, x2 - 2, y2 - 2], fill=bg_color)

            prob = prob_df.loc[r, c]
            cx, cy = x1 + cell_px // 2, y1 + cell_px // 2

            if (r, c) in preset_cats:
                draw.text((cx - 18, cy - 8), "PRESET", fill=(0, 0, 0))
            elif np.isclose(prob, 1.0):
                draw.ellipse(
                    [cx - 18, cy - 18, cx + 18, cy + 18],
                    fill=(20, 20, 20),
                    outline=(255, 255, 255),
                    width=2,
                )
                draw.text((cx - 10, cy - 6), "CAT", fill=(255, 255, 255))
            elif (r, c) in blocked_cells:
                draw.text((cx - 4, cy - 6), "X", fill=(60, 60, 60))
            elif prob > 0:
                draw.text((cx - 14, cy - 6), f"{prob:.0%}", fill=(0, 0, 0))
            else:
                draw.text((cx - 3, cy - 6), "·", fill=(80, 80, 80))

    return img


# ---------------------------------------------------------
# 4. STREAMLIT UI
# ---------------------------------------------------------
st.title("🐱 Meowdoku Pandas Probability Solver")
uploaded_file = st.file_uploader("Upload a Meowdoku screenshot", type=["png", "jpg", "jpeg"])

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    try:
        n, regions, region_palette, preset_cats, blocked_cells = parse_screenshot(bgr_img)
        ignore_x = st.checkbox("Respect white 'X' marks placed on the board", value=True)
        prob_df, colors_df, num_solutions = solve_with_pandas_probs(
            regions, preset_cats, blocked_cells if ignore_x else set()
        )

        st.success(
            f"Detected **{n}×{n}** board | **{len(preset_cats)}** preset cat(s) | "
            f"**{len(blocked_cells)}** X-mark(s) | **{num_solutions}** valid solution(s)."
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Solved Board Overlay")
            solved_img = render_solved_board(
                regions, region_palette, prob_df, preset_cats, blocked_cells if ignore_x else set()
            )
            st.image(solved_img, use_container_width=True)

        with col2:
            st.subheader("Pandas Probability DataFrame")
            display_df = prob_df.copy()
            display_df.index = [f"R{i+1}" for i in range(n)]
            display_df.columns = [f"C{i+1}" for i in range(n)]
            st.dataframe(
                display_df.style.format("{:.2f}").background_gradient(
                    cmap="YlGn", vmin=0, vmax=1
                )
            )

        with st.expander("Detected Region ID DataFrame"):
            reg_display = colors_df.copy()
            reg_display.index = [f"R{i+1}" for i in range(n)]
            reg_display.columns = [f"C{i+1}" for i in range(n)]
            st.dataframe(reg_display)

    except Exception as e:
        st.error(f"Error solving board: {e}")
