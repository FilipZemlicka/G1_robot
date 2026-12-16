import argparse
import sys

import cv2
import numpy as np
import pyrealsense2 as rs


# Rozlišení a snímková frekvence barevného streamu přímo z kamery.
# Na zde připojené kameře (USB 2.0): 640 × 480 / 30 FPS, 1280 × 800 / 8 FPS.
# Příklady pro USB 3: 640 × 360 / 30 FPS, 1280 × 800 / 30 FPS.
# Dostupné kombinace zobrazí přepínač --list-modes.
WIDTH = 640
HEIGHT = 360
FPS = 30


def color_modes(device):
    modes = set()
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if profile.stream_type() == rs.stream.color and profile.format() == rs.format.bgr8:
                video = profile.as_video_stream_profile()
                modes.add((video.width(), video.height(), video.fps()))
    return sorted(modes)


def print_modes(modes):
    print("Dostupné barevné režimy:")
    for width, height, fps in modes:
        print(f"  {width} × {height} při {fps} FPS")


def main():
    parser = argparse.ArgumentParser(description="Živý barevný náhled z RealSense D455.")
    parser.add_argument("--list-modes", action="store_true", help="Vypíše dostupné režimy kamery.")
    args = parser.parse_args()

    context = rs.context()
    for device in context.query_devices():
        # USB product ID modelu D455.
        if device.get_info(rs.camera_info.product_id).upper() == "0B5C":
            break
    else:
        print("RealSense D455 nebyla nalezena.", file=sys.stderr)
        return 1

    modes = color_modes(device)
    if not modes:
        print("Kamera nenabízí žádný barevný režim BGR8.", file=sys.stderr)
        return 1
    if args.list_modes:
        print_modes(modes)
        return 0
    if (WIDTH, HEIGHT, FPS) not in modes:
        print(f"Režim {WIDTH} × {HEIGHT} při {FPS} FPS není dostupný.", file=sys.stderr)
        print_modes(modes)
        return 1

    pipeline = rs.pipeline(context)
    config = rs.config()
    config.enable_device(device.get_info(rs.camera_info.serial_number))
    # OpenCV očekává barevné kanály v pořadí BGR.
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

    window = f"RealSense D455 RGB | {WIDTH} × {HEIGHT} | {FPS} FPS"
    pipeline.start(config)
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, WIDTH, HEIGHT)
        while True:
            color_frame = pipeline.wait_for_frames().get_color_frame()
            if color_frame:
                cv2.imshow(window, np.asanyarray(color_frame.get_data()))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # GTK podporuje dotaz na AUTOSIZE i u okna s měnitelnou velikostí.
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_AUTOSIZE) < 0:
                    break
            except cv2.error as error:
                if error.code != cv2.Error.StsNullPtr:
                    raise
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (RuntimeError, cv2.error) as error:
        sys.exit(f"Chyba při práci s kamerou nebo náhledem: {error}")
