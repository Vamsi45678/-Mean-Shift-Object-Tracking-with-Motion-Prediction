
import cv2
import numpy as np
import glob
import os
import argparse

def try_parse_bbox_from_line(line):
    line = line.strip().replace('\t', ' ').replace(',', ' ')
    parts = [p for p in line.split(' ') if p != '']
    try:
        nums = list(map(float, parts))
    except:
        return None
    if len(nums) >= 4:
        a, b, c, d = nums[0], nums[1], nums[2], nums[3]
        if (c > a and d > b) and (abs(round(c) - round(a)) > 1 and abs(round(d) - round(b)) > 1):
            w = c - a
            h = d - b
            if w > 0 and h > 0:
                return (int(round(a)), int(round(b)), int(round(w)), int(round(h)))
        return (int(round(a)), int(round(b)), int(round(c)), int(round(d)))
    return None

def load_groundtruth_list(gt_path):
    if not os.path.exists(gt_path):
        return None
    bboxes = []
    with open(gt_path, 'r') as f:
        for line in f:
            if line.strip() == '':
                continue
            bb = try_parse_bbox_from_line(line)
            if bb is not None:
                bboxes.append(bb)
    return bboxes if len(bboxes) > 0 else None

def build_histogram(frame, window):
    x, y, w, h = window
    roi = frame[y:y+h, x:x+w]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_roi, np.array((0, 30, 32)), np.array((180, 255, 255)))
    roi_hist = cv2.calcHist([hsv_roi], [0, 1], mask, [180, 256], [0, 180, 0, 256])
    cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)
    return roi_hist

def mean_shift_track_sequence(image_files, init_window, gt_bboxes=None, show=True, save_path=None):
    term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1)
    first_frame = cv2.imread(image_files[0])
    roi_hist = build_histogram(first_frame, init_window)

    track_window = init_window
    prev_center = (init_window[0] + init_window[2]/2.0, init_window[1] + init_window[3]/2.0)
    velocity = (0.0, 0.0)

    out_writer = None
    if save_path:
        h, w, _ = first_frame.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(save_path, fourcc, 20.0, (w, h))

    for i, img_path in enumerate(image_files):
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        px = int(round(track_window[0] + velocity[0]))
        py = int(round(track_window[1] + velocity[1]))
        pw, ph = track_window[2], track_window[3]
        predicted_window = (max(0, px), max(0, py), pw, ph)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0, 1], roi_hist, [0, 180, 0, 256], 1)
        ret, new_window = cv2.meanShift(backproj, predicted_window, term_crit)

        x, y, w, h = new_window
        x2 = max(0, min(frame.shape[1], x + w))
        y2 = max(0, min(frame.shape[0], y + h))
        confidence = float(np.mean(backproj[y:y2, x:x2])) / 255.0 if x2 > x and y2 > y else 0.0

        new_center = (x + w/2.0, y + h/2.0)
        vx = new_center[0] - prev_center[0]
        vy = new_center[1] - prev_center[1]
        alpha = 0.6
        velocity = (alpha * vx + (1-alpha) * velocity[0], alpha * vy + (1-alpha) * velocity[1])
        prev_center = new_center
        track_window = new_window

        vis = frame.copy()
        cv2.rectangle(vis, (predicted_window[0], predicted_window[1]), (predicted_window[0]+predicted_window[2], predicted_window[1]+predicted_window[3]), (255, 0, 0), 2)
        cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)
        if gt_bboxes is not None and i < len(gt_bboxes):
            gx, gy, gw, gh = gt_bboxes[i]
            cv2.rectangle(vis, (gx, gy), (gx+gw, gy+gh), (0, 0, 255), 2)

        cv2.putText(vis, f"Conf: {confidence:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(vis, f"Frame: {i+1}/{len(image_files)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        if out_writer:
            out_writer.write(vis)

        if show:
            cv2.imshow('Mean-Shift Tracking', vis)
            if cv2.waitKey(30) & 0xFF == 27:
                break

    if out_writer:
        out_writer.release()
    if show:
        cv2.destroyAllWindows()

def run_on_folder(base_path, show=True):
    img_folder = os.path.join(base_path, 'img')
    image_files = sorted(glob.glob(os.path.join(img_folder, '*.*')))
    if len(image_files) == 0:
        raise RuntimeError(f"No images found in {img_folder}")

    gt_path = os.path.join(base_path, 'groundtruth.txt')
    gt_bboxes = load_groundtruth_list(gt_path)

    if gt_bboxes is not None and len(gt_bboxes) > 0:
        init_window = gt_bboxes[0]
        print("Using first line of groundtruth.txt as initial bbox:", init_window)
    else:
        first_frame = cv2.imread(image_files[0])
        print("Select ROI on first frame")
        r = cv2.selectROI('Select ROI', first_frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow('Select ROI')
        init_window = (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    # Save video to Assignment-6 folder
    save_path = r"C:\\Users\\VAMSI\\Documents\\IITG\\Sem-1\\Video analytics\\Assignment-6\\horse_mean_shift_output.mp4"
    print(f"Saving output video to: {save_path}")

    mean_shift_track_sequence(image_files, init_window, gt_bboxes, show=show, save_path=save_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default=r"C:\\Users\\VAMSI\\Documents\\IITG\\Sem-1\\Video analytics\\Assignment-6\\horse", help='Base folder containing horse_1 .. horse_5')
    parser.add_argument('--folder', type=str, default='horse_1', help='Which horse_x folder to run on')
    args = parser.parse_args()

    seq_path = os.path.join(args.base_dir, args.folder)
    if not os.path.exists(seq_path):
        raise RuntimeError(f"Sequence folder not found: {seq_path}")

    run_on_folder(seq_path)
