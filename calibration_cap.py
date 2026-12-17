"""Windows 11: two USB Arducams, Space saves a stationary calibration pair.
Install: py -m pip install opencv-python numpy
Run: py capture_calibration_pairs.py --top 0 --bottom 1
Software capture is NOT hardware exposure synchronisation.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np


def utc():
    return datetime.now(timezone.utc).isoformat()


def camera(index, args):
    backend = cv2.CAP_DSHOW if args.backend == 'dshow' else cv2.CAP_MSMF
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {index}. Close Camera/Teams/Zoom and check USB connections and camera permissions.')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    return cap


def acquire(top, bottom):
    # Grab both BEFORE slower image retrieval. Times are host-call times,
    # not sensor exposure timestamps and not a bound on exposure skew.
    times = [time.perf_counter_ns()]
    ok_top = top.grab()
    times.append(time.perf_counter_ns())
    ok_bottom = bottom.grab()
    times.append(time.perf_counter_ns())
    if not (ok_top and ok_bottom):
        return None
    ok_top, a = top.retrieve()
    ok_bottom, b = bottom.retrieve()
    if not (ok_top and ok_bottom) or a is None or b is None:
        return None
    return a, b, {'utc_after_retrieval': utc(),
                  'host_top_grab_ms': (times[1]-times[0])/1e6,
                  'host_bottom_grab_ms': (times[2]-times[1])/1e6,
                  'host_pair_grab_ms': (times[2]-times[0])/1e6,
                  'timing_note': 'Host call durations only; exposure offset unknown.'}


def panel(frame, label):
    # Resize preview ONLY. Saved frames keep their original pixels.
    scale = min(600/frame.shape[1], 430/frame.shape[0])
    small = cv2.resize(frame, (round(frame.shape[1]*scale), round(frame.shape[0]*scale)))
    canvas = np.zeros((470, 600, 3), np.uint8)
    canvas[40:40+small.shape[0], :small.shape[1]] = small
    cv2.putText(canvas, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--top', type=int, default=0, help='Camera index; may not correspond to physical position')
    parser.add_argument('--bottom', type=int, default=1)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=float, default=30, help='Requested stream rate; 30 is enough for a stationary board')
    parser.add_argument('--backend', choices=['dshow', 'msmf'], default='dshow')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'calibration_captures')
    args = parser.parse_args()
    if args.top == args.bottom:
        parser.error('Top and bottom must be different camera indices.')
    if min(args.width, args.height, args.fps) <= 0:
        parser.error('Dimensions and FPS must be positive.')
    caps = []
    try:
        top = camera(args.top, args)
        caps.append(top)
        bottom = camera(args.bottom, args)
        caps.append(bottom)
        print('Warming streams. Check TOP/BOTTOM by briefly covering each lens.')
        pair = None
        for _ in range(30):
            pair = acquire(top, bottom)
        if pair is None:
            raise RuntimeError('Could not read both cameras. Try separate USB ports, a lower FPS, or --backend msmf.')
        expected = (args.height, args.width)
        for role, frame in zip(['top', 'bottom'], pair[:2]):
            if frame.shape[:2] != expected:
                raise RuntimeError(f'{role} returned {frame.shape[1]}x{frame.shape[0]}, not requested {args.width}x{args.height}. No calibration images saved. Choose a supported resolution deliberately and use it throughout.')
        session = args.output.expanduser()/datetime.now(timezone.utc).strftime('session_%Y%m%dT%H%M%S_%fZ')
        session.mkdir(parents=True, exist_ok=False)
        info = {'created_utc': utc(), 'opencv': cv2.__version__, 'requested': vars(args).copy(),
                'capture_type': 'Software paired capture; board and rig must remain stationary.',
                'reported_fps': {'top': top.get(cv2.CAP_PROP_FPS), 'bottom': bottom.get(cv2.CAP_PROP_FPS)},
                'actual_dimensions': [args.width, args.height],
                'focus_note': 'Set manual lens focus before calibration; do not refocus later.'}
        info['requested']['output'] = str(args.output)
        (session/'session.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(f'Saving in: {session.resolve()}')
        print('SPACE = save next pair | Q or Esc = quit. Keep board still until SAVED appears.')
        print('Reported FPS (not measured):', info['reported_fps'])
        count = 0
        failures = 0
        pending = False
        message = 'SPACE: save pair | Q: quit | Hold board and rig still'
        title = 'Calibration pairs - TOP and BOTTOM'
        while True:
            pair = acquire(top, bottom)
            if pair is None:
                failures += 1
                pending = False
                if failures >= 5:
                    raise RuntimeError('Repeated frame failures; stopped rather than saving a stale/unpaired frame.')
                if cv2.waitKey(10) & 0xff in (27, ord('q')):
                    break
                continue
            failures = 0
            a, b, timing = pair
            if a.shape[:2] != expected or b.shape[:2] != expected:
                raise RuntimeError('Stream dimensions changed. Stopped; keep resolution fixed for calibration.')
            if pending:
                number = count+1
                directory = session/f'pair_{number:03d}'
                directory.mkdir(exist_ok=False)
                # JSON completion marker is written only after BOTH PNGs succeed.
                if not cv2.imwrite(str(directory/'top.png'), a) or not cv2.imwrite(str(directory/'bottom.png'), b):
                    raise RuntimeError(f'PNG write failed: {directory}. Pair without pair.json is incomplete; do not use it.')
                (directory/'pair.json').write_text(json.dumps({'pair': number, 'top_index': args.top, 'bottom_index': args.bottom, **timing}, indent=2), encoding='utf-8')
                count = number
                message = f'SAVED pair {count:03d}. Move board, then hold still. SPACE: save | Q: quit'
                print(f'SAVED {directory.name}', flush=True)
                pending = False
            preview = np.hstack([panel(a, f'TOP - device {args.top}'), panel(b, f'BOTTOM - device {args.bottom}')])
            footer = np.zeros((45, 1200, 3), np.uint8)
            cv2.putText(footer, message, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .53, (80, 255, 80), 1)
            cv2.imshow(title, np.vstack([preview, footer]))
            key = cv2.waitKey(1) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                pending = True
                message = 'Capturing next pair - HOLD STILL'
        print(f'Finished: {count} complete pairs in {session.resolve()}')
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, cv2.error) as error:
        print(f'ERROR: {error}')
        raise SystemExit(1)