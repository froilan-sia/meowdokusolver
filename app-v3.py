import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.cluster import AgglomerativeClustering

st.set_page_config(page_title="Meowdoku Solver", page_icon="🐱", layout="wide")


# ---------------------------------------------------------
# 1. COMPUTER VISION: BOARD, COLORS & EXISTING CATS
# ---------------------------------------------------------
def parse_screenshot(bgr_img, warp_size=800):
    min_bgr = np.min(bgr_img, axis=2)
    _, mask = cv2.threshold(min_bgr, 232, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = bgr_img.shape[:2]
    min_tile_w, max_tile_w = img_w * 0.055, img_w * 0.14

    raw_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if min_tile_w < w < max_tile_w and 0.85 < (w / float(h)) < 1.18:
            raw_boxes.append((x, y, x + w, y + h, w, h))

    if len(raw_boxes) < 16:
        raise ValueError(f"Could not detect enough grid tiles (found {len(raw_boxes)}).")

    # Keep only boxes matching the median tile width/height (eliminates circular buttons below the grid)
    widths = np.array([b[4] for b in raw_boxes])
    med_w = np.median(widths)
    tile_boxes = [
        (b[0], b[1], b[2], b[3])
        for b in raw_boxes
        if abs(b[4] - med_w) <= med_w * 0.12 and abs(b[5] - med_w) <= med_w * 0.12
    ]

    # Group into contiguous vertical rows (gap between adjacent grid rows is ~6-10% of tile width,
    # whereas the gap to the bottom power-up buttons is > 45% of tile width)
    tile_boxes.sort(key=lambda b: b[1])
    clusters = [[tile_boxes[0]]]
    for box in tile_boxes[1:]:
        if box[1] - clusters[-1][-1][3] > med_w * 0.45:
            clusters.append([box])
        else:
            clusters[-1].append(box)
    grid_boxes = max(clusters, key=len)

    boxes = np.array(grid_boxes)
    x_min, y_min = boxes[:, 0].min(), boxes[:, 1].min()
    x_max, y_max = boxes[:, 2].max(), boxes[:, 3].max()

    # Infer grid size N from the spacing between adjacent tile centers
    cx = np.sort((boxes[:, 0] + boxes[:, 2]) / 2.0)
    cy = np.sort((boxes[:, 1] + boxes[:, 3]) / 2.0)
    dx = np.diff(cx)
    dy = np.diff(cy)
    step_x = np.median(dx[dx > med_w * 0.7])
    step_y = np.median(dy[dy > med_w * 0.7])
    pitch = (step_x + step_y) / 2.0

    n_x = int(round((x_max - x_min) / pitch))
    n_y = int(round((y_max - y_min) / pitch))
    n = n_x if n_x == n_y else int(round((n_x + n_y) / 2))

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

    for r in range(n):
        for c in range(n):
            y1, x1 = int(r * cell_size), int(c * cell_size)
            y2, x2 = int((r + 1) * cell_size), int((c + 1) * cell_size)

            cell_lab = lab_board[y1:y2, x1:x2]
            cell_bgr = warped[y1:y2, x1:x2]
            cell_gray = gray_board[y1:y2, x1:x2]
            ch, cw = cell_lab.shape[:2]

            # Sample 4 outer corner rim patches (avoids center icon & pre-placed cats)
            patches_lab = [
                cell_lab[int(ch * 0.12):int(ch * 0.22), int(cw * 0.12):int(cw * 0.22)],
                cell_lab[int(ch * 0.12):int(ch * 0.22), int(cw * 0.78):int(cw * 0.88)],
                cell_lab[int(ch * 0.78):int(ch * 0.88), int(cw * 0.12):int(cw * 0.22)],
                cell_lab[int(ch * 0.78):int(ch * 0.88), int(cw * 0.78):int(cw * 0.88)],
            ]
            patches_bgr = [
                cell_bgr[int(ch * 0.12):int(ch * 0.22), int(cw * 0.12):int(cw * 0.22)],
                cell_bgr[int(ch * 0.12):int(ch * 0.22), int(cw * 0.78):int(cw * 0.88)],
                cell_bgr[int(ch * 0.78):int(ch * 0.88), int(cw * 0.12):int(cw * 0.22)],
                cell_bgr[int(ch * 0.78):int(ch * 0.88), int(cw * 0.78):int(cw * 0.88)],
            ]
            rim_lab_features.append(
                np.median(np.vstack([p.reshape(-1, 3) for p in patches_lab]), axis=0)
            )
            bgr_med = np.median(
                np.vstack([p.reshape(-1, 3) for p in patches_bgr]), axis=0
            )
            rim_rgb_colors.append((int(bgr_med[2]), int(bgr_med[1]), int(bgr_med[0])))

            # Detect pre-placed cats: cats have both very dark outlines/ears (< 65)
            # AND bright white fur (> 235) inside the center of the tile
            center_gray = cell_gray[int(ch * 0.25):int(ch * 0.75), int(cw * 0.25):int(cw * 0.75)]
            has_black = np.mean(center_gray < 65) > 0.04
            has_white = np.mean(center_gray > 235) > 0.04
            if has_black and has_white:
                preset_cats.append((r, c))

    # Ward linkage separates subtle pastel shades cleanly without splitting uniform regions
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

    return n, regions, region_palette, preset_cats


# ---------------------------------------------------------
# 2. LOGICAL SOLVER WITH STEP-BY-STEP EXPLANATIONS
# ---------------------------------------------------------
def solve_step_by_step(regions, preset_cats):
    n = regions.shape[0]
    state = np.zeros((n, n), dtype=int)
    steps = []

    def place_cat(r, c, reason):
        if state[r, c] == 1:
            return
        state[r, c] = 1
        reg = regions[r, c]
        for i in range(n):
            if i != c and state[r, i] == 0:
                state[r, i] = -1
            if i != r and state[i, c] == 0:
                state[i, c] = -1
        for rr in range(n):
            for cc in range(n):
                if (rr, cc) != (r, c) and regions[rr, cc] == reg and state[rr, cc] == 0:
                    state[rr, cc] = -1
                if (
                    abs(rr - r) <= 1
                    and abs(cc - c) <= 1
                    and (rr, cc) != (r, c)
                    and state[rr, cc] == 0
                ):
                    state[rr, cc] = -1
        steps.append({"state": state.copy(), "move": (r, c), "reason": reason})

    for r, c in preset_cats:
        place_cat(
            r,
            c,
            f"Detected existing cat at Row {r + 1}, Col {c + 1} and crossed out its row, column, color, and neighbors.",
        )

    while np.sum(state == 1) < n:
        progress = False

        # Rule 1: Last spot in a Row, Column, or Color Region
        for r in range(n):
            if 1 not in state[r]:
                opens = [c for c in range(n) if state[r, c] == 0]
                if len(opens) == 1:
                    c = opens[0]
                    place_cat(
                        r,
                        c,
                        f"**Last spot in Row {r + 1}:** Only R{r + 1}C{c + 1} remains open.",
                    )
                    progress = True
                    break
        if progress:
            continue

        for c in range(n):
            if 1 not in state[:, c]:
                opens = [r for r in range(n) if state[r, c] == 0]
                if len(opens) == 1:
                    r = opens[0]
                    place_cat(
                        r,
                        c,
                        f"**Last spot in Column {c + 1}:** Only R{r + 1}C{c + 1} remains open.",
                    )
                    progress = True
                    break
        if progress:
            continue

        for reg in range(n):
            cells = [(r, c) for r in range(n) for c in range(n) if regions[r, c] == reg]
            if not any(state[r, c] == 1 for r, c in cells):
                opens = [(r, c) for r, c in cells if state[r, c] == 0]
                if len(opens) == 1:
                    r, c = opens[0]
                    place_cat(
                        r,
                        c,
                        f"**Last spot in Color Region {reg + 1}:** Only R{r + 1}C{c + 1} remains open.",
                    )
                    progress = True
                    break
        if progress:
            continue

        # Rule 2: Color fits in one line (Row or Column elimination)
        for reg in range(n):
            cells = [(r, c) for r in range(n) for c in range(n) if regions[r, c] == reg]
            if any(state[r, c] == 1 for r, c in cells):
                continue
            opens = [(r, c) for r, c in cells if state[r, c] == 0]
            if len(opens) >= 2:
                rows_set = {r for r, _ in opens}
                cols_set = {c for _, c in opens}
                if len(rows_set) == 1:
                    target_r = next(iter(rows_set))
                    eliminated = [
                        c
                        for c in range(n)
                        if state[target_r, c] == 0 and regions[target_r, c] != reg
                    ]
                    if eliminated:
                        for c in eliminated:
                            state[target_r, c] = -1
                        steps.append(
                            {
                                "state": state.copy(),
                                "move": None,
                                "reason": f"**Color fits one row:** All open cells for Color {reg + 1} lie in Row {target_r + 1}, ruling out other cells in Row {target_r + 1}.",
                            }
                        )
                        progress = True
                        break
                if len(cols_set) == 1:
                    target_c = next(iter(cols_set))
                    eliminated = [
                        r
                        for r in range(n)
                        if state[r, target_c] == 0 and regions[r, target_c] != reg
                    ]
                    if eliminated:
                        for r in eliminated:
                            state[r, target_c] = -1
                        steps.append(
                            {
                                "state": state.copy(),
                                "move": None,
                                "reason": f"**Color fits one column:** All open cells for Color {reg + 1} lie in Column {target_c + 1}, ruling out other cells in Column {target_c + 1}.",
                            }
                        )
                        progress = True
                        break
        if progress:
            continue

        # Fallback: Backtracking search for remaining cats
        sol = backtrack_remaining(regions, state)
        if sol is None:
            return None
        for r in range(n):
            for c in range(n):
                if sol[r, c] == 1 and state[r, c] != 1:
                    place_cat(
                        r,
                        c,
                        f"**Logical deduction / trial:** Placing a cat at R{r + 1}C{c + 1} is required to avoid a dead end.",
                    )
        break

    return steps


def backtrack_remaining(regions, init_state):
    n = regions.shape[0]
    grid = init_state.copy()
    cols_used = {c for r in range(n) for c in range(n) if grid[r, c] == 1}
    regs_used = {regions[r, c] for r in range(n) for c in range(n) if grid[r, c] == 1}
    row_cat = {r: c for r in range(n) for c in range(n) if grid[r, c] == 1}

    unsolved_rows = sorted(
        [r for r in range(n) if r not in row_cat],
        key=lambda r: sum(1 for c in range(n) if grid[r, c] == 0),
    )

    def dfs(idx):
        if idx == len(unsolved_rows):
            return True
        r = unsolved_rows[idx]
        for c in range(n):
            if grid[r, c] != 0 or c in cols_used or regions[r, c] in regs_used:
                continue
            if any(
                abs(pr - r) <= 1 and abs(pc - c) <= 1 for pr, pc in row_cat.items()
            ):
                continue
            row_cat[r] = c
            cols_used.add(c)
            regs_used.add(regions[r, c])
            if dfs(idx + 1):
                return True
            del row_cat[r]
            cols_used.remove(c)
            regs_used.remove(regions[r, c])
        return False

    if dfs(0):
        out = np.zeros((n, n), dtype=int)
        for r, c in row_cat.items():
            out[r, c] = 1
        return out
    return None


# ---------------------------------------------------------
# 3. BOARD RENDERER
# ---------------------------------------------------------
def render_board_image(regions, palette, board_state, highlight=None, tile_px=64):
    n = regions.shape[0]
    gap = 6
    size = n * tile_px + (n + 1) * gap
    img = Image.new("RGB", (size, size), (248, 246, 242))
    draw = ImageDraw.Draw(img)

    for r in range(n):
        for c in range(n):
            x1 = gap + c * (tile_px + gap)
            y1 = gap + r * (tile_px + gap)
            x2, y2 = x1 + tile_px, y1 + tile_px
            color = palette[regions[r, c]]
            draw.rounded_rectangle([x1, y1, x2, y2], radius=10, fill=color)

            if highlight == (r, c):
                draw.rounded_rectangle(
                    [x1, y1, x2, y2], radius=10, outline=(20, 20, 20), width=4
                )

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            val = board_state[r, c]
            if val == 1:
                draw.ellipse(
                    [cx - 16, cy - 16, cx + 16, cy + 16],
                    fill=(255, 255, 255),
                    outline=(30, 30, 30),
                    width=3,
                )
                draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(30, 30, 30))
            elif val == -1:
                m = 10
                draw.line([cx - m, cy - m, cx + m, cy + m], fill=(60, 60, 60), width=3)
                draw.line([cx - m, cy + m, cx + m, cy - m], fill=(60, 60, 60), width=3)

    return img


# ---------------------------------------------------------
# 4. STREAMLIT UI
# ---------------------------------------------------------
st.title("🐱 Meowdoku Step-by-Step Solver")
st.caption(
    "Upload a Meowdoku screenshot to see every move explained step-by-step or jump straight to the final solution."
)

uploaded = st.file_uploader(
    "Upload a Meowdoku screenshot (PNG / JPG)", type=["png", "jpg", "jpeg"]
)

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if "last_file" not in st.session_state or st.session_state.last_file != uploaded.name:
        try:
            n, regions, palette, preset_cats = parse_screenshot(bgr_img)
            st.session_state.last_file = uploaded.name
            st.session_state.n = n
            st.session_state.regions = regions
            st.session_state.palette = palette
            st.session_state.preset_cats = preset_cats
            st.session_state.step_idx = 0
        except Exception as e:
            st.error(f"Could not read board: {e}")
            st.stop()

    n = st.session_state.n
    regions = st.session_state.regions
    palette = st.session_state.palette
    preset_cats = st.session_state.preset_cats

    steps = solve_step_by_step(regions, preset_cats)

    # Show detected board preview + Editor so user can inspect immediately
    with st.expander(
        "🛠️ Board read wrong? Inspect detected colors & edit preset cats",
        expanded=(steps is None),
    ):
        st.write(
            f"**Detected Grid:** {n}×{n} | **Detected Preset Cats:** {[(r + 1, c + 1) for r, c in preset_cats]}"
        )
        preview_state = np.zeros((n, n), dtype=int)
        for pr, pc in preset_cats:
            preview_state[pr, pc] = 1
        st.image(
            render_board_image(regions, palette, preview_state, tile_px=36),
            caption="Detected board colors & preset cats",
        )

        col_e1, col_e2, col_e3 = st.columns(3)
        edit_r = col_e1.number_input("Row (1-indexed)", 1, n, 1) - 1
        edit_c = col_e2.number_input("Col (1-indexed)", 1, n, 1) - 1
        edit_reg = (
            col_e3.number_input(
                "Assign Color Region ID", 1, n, int(regions[edit_r, edit_c]) + 1
            )
            - 1
        )

        b1, b2, b3 = st.columns(3)
        if b1.button("Apply Color Change"):
            st.session_state.regions[edit_r, edit_c] = edit_reg
            st.rerun()
        if b2.button("Toggle Preset Cat at Cell"):
            if (edit_r, edit_c) in st.session_state.preset_cats:
                st.session_state.preset_cats.remove((edit_r, edit_c))
            else:
                st.session_state.preset_cats.append((edit_r, edit_c))
            st.rerun()
        if b3.button("Clear All Preset Cats"):
            st.session_state.preset_cats = []
            st.rerun()

    if not steps:
        st.error(
            "No valid solution found. Check the detected board preview above to fix any misread tile color or preset cat."
        )
    else:
        mode = st.radio(
            "How do you want the answer?",
            ["Step-by-step solution", "Final solution"],
            horizontal=True,
        )

        left_col, right_col = st.columns([1.2, 1])

        if mode == "Final solution":
            final_step = steps[-1]
            with left_col:
                st.image(
                    render_board_image(regions, palette, final_step["state"]),
                    use_container_width=True,
                )
            with right_col:
                st.success(f"Solved {n}×{n} board in {len(steps)} logical steps!")
                cats = [
                    (r + 1, c + 1)
                    for r in range(n)
                    for c in range(n)
                    if final_step["state"][r, c] == 1
                ]
                st.write("**Cat Locations (Row, Col):**", cats)
        else:
            max_idx = len(steps) - 1
            st.session_state.step_idx = min(st.session_state.step_idx, max_idx)

            nav1, nav2, nav3 = st.columns([1, 2, 1])
            if nav1.button("⬅️ Previous", disabled=(st.session_state.step_idx == 0)):
                st.session_state.step_idx -= 1
                st.rerun()
            nav2.markdown(
                f"<h4 style='text-align:center;'>Step {st.session_state.step_idx + 1} of {len(steps)}</h4>",
                unsafe_allow_html=True,
            )
            if nav3.button("Next ➡️", disabled=(st.session_state.step_idx == max_idx)):
                st.session_state.step_idx += 1
                st.rerun()

            cur = steps[st.session_state.step_idx]
            with left_col:
                st.image(
                    render_board_image(
                        regions, palette, cur["state"], highlight=cur["move"]
                    ),
                    use_container_width=True,
                )
            with right_col:
                st.info(cur["reason"])
                with st.expander("View all steps so far"):
                    for i, s in enumerate(steps[: st.session_state.step_idx + 1], 1):
                        st.markdown(f"{i}. {s['reason']}")
