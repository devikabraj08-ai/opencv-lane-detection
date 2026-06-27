import cv2
import numpy as np
import time
import os

# ============================================================
# Configuration
# ============================================================

INPUT_VIDEO = "input/road_car_view.mp4"
OUTPUT_VIDEO = "output/output.mp4"

os.makedirs("output", exist_ok=True)

# Gaussian Blur
GAUSSIAN_KERNEL = (5, 5)

# Canny Edge Detection
CANNY_LOW = 50
CANNY_HIGH = 150

# Hough Transform
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 50
MIN_LINE_LENGTH = 40
MAX_LINE_GAP = 50

# Lane Parameters
MIN_SLOPE = 0.3
MIN_SEGMENT_LENGTH = 40

# Temporal Smoothing
SMOOTHING_ALPHA = 0.2

# Steering
STEERING_THRESHOLD = 30

# Overlay
LANE_OVERLAY_ALPHA = 0.30

# Previous frame lanes
previous_left = None
previous_right = None


# ============================================================
# Helper Functions
# ============================================================

def region_of_interest(image):
    """
    Apply trapezoidal region of interest mask.
    """

    height, width = image.shape[:2]

    polygon = np.array([[
        (150, height),
        (width - 150, height),
        (width // 2 + 120, height // 2 + 40),
        (width // 2 - 120, height // 2 + 40)
    ]], dtype=np.int32)

    mask = np.zeros_like(image)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(image, mask)


def fit_lane(lines, height):
    """
    Fit one lane using linear regression.
    """

    if len(lines) == 0:
        return None

    x_points = []
    y_points = []

    for x1, y1, x2, y2 in lines:

        x_points.extend([x1, x2])
        y_points.extend([y1, y2])

    slope, intercept = np.polyfit(x_points, y_points, 1)

    if abs(slope) < 1e-6:
        return None

    y_bottom = height
    y_top = int(height * 0.6)

    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)

    return np.array([
        x_bottom,
        y_bottom,
        x_top,
        y_top
    ])


def smooth_lane(current_lane, previous_lane):
    """
    Exponential Moving Average smoothing.
    """

    if current_lane is None:
        return previous_lane

    if previous_lane is None:
        return current_lane.astype(float)

    return (
        (1 - SMOOTHING_ALPHA) * previous_lane +
        SMOOTHING_ALPHA * current_lane
    )


def calculate_offset(vehicle_center, lane_center):
    """
    Calculate lateral offset.
    """

    return vehicle_center - lane_center


def steering_direction(offset):
    """
    Decide steering direction.
    """

    if offset > STEERING_THRESHOLD:
        return "Turn Left"

    elif offset < -STEERING_THRESHOLD:
        return "Turn Right"

    return "Go Straight"
# ============================================================
# Main Program
# ============================================================

video = cv2.VideoCapture(INPUT_VIDEO)

if not video.isOpened():
    raise FileNotFoundError(f"Cannot open video: {INPUT_VIDEO}")

frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_fps = video.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    video_fps,
    (frame_width, frame_height)
)

previous_time = time.time()

while True:

    ret, frame = video.read()

    if not ret:
        print("Finished processing video.")
        break

    height, width = frame.shape[:2]
    image_center = width // 2

    # --------------------------------------------------------
    # Pre-processing
    # --------------------------------------------------------

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray,
        GAUSSIAN_KERNEL,
        0
    )

    edges = cv2.Canny(
        blurred,
        CANNY_LOW,
        CANNY_HIGH
    )

    roi = region_of_interest(edges)

    # --------------------------------------------------------
    # Hough Line Detection
    # --------------------------------------------------------

    detected_lines = cv2.HoughLinesP(
        roi,
        rho=HOUGH_RHO,
        theta=HOUGH_THETA,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP
    )

    left_lines = []
    right_lines = []

    if detected_lines is not None:

        for line in detected_lines:

            x1, y1, x2, y2 = line[0]

            if x1 == x2:
                continue

            slope = (y2 - y1) / (x2 - x1)

            length = np.hypot(
                x2 - x1,
                y2 - y1
            )

            if length < MIN_SEGMENT_LENGTH:
                continue

            if (
                slope < -MIN_SLOPE and
                x1 < image_center and
                x2 < image_center
            ):
                left_lines.append((x1, y1, x2, y2))

            elif (
                slope > MIN_SLOPE and
                x1 > image_center and
                x2 > image_center
            ):
                right_lines.append((x1, y1, x2, y2))

    # --------------------------------------------------------
    # Lane Estimation
    # --------------------------------------------------------

    left_lane = fit_lane(left_lines, height)
    right_lane = fit_lane(right_lines, height)

    previous_left = smooth_lane(
        left_lane,
        previous_left
    )

    previous_right = smooth_lane(
        right_lane,
        previous_right
    )

    if previous_left is not None:
        left_lane = previous_left.astype(int)

    if previous_right is not None:
        right_lane = previous_right.astype(int)

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    if left_lane is not None and right_lane is not None:

        lane_polygon = np.array([[
            (left_lane[0], left_lane[1]),
            (left_lane[2], left_lane[3]),
            (right_lane[2], right_lane[3]),
            (right_lane[0], right_lane[1])
        ]], dtype=np.int32)

        overlay = frame.copy()

        cv2.fillPoly(
            overlay,
            lane_polygon,
            (0, 255, 0)
        )

        frame = cv2.addWeighted(
            overlay,
            LANE_OVERLAY_ALPHA,
            frame,
            1 - LANE_OVERLAY_ALPHA,
            0
        )

        cv2.line(
            frame,
            (left_lane[0], left_lane[1]),
            (left_lane[2], left_lane[3]),
            (255, 0, 0),
            5
        )

        cv2.line(
            frame,
            (right_lane[0], right_lane[1]),
            (right_lane[2], right_lane[3]),
            (0, 0, 255),
            5
        )        # --------------------------------------------------------
        # Lane Centre
        # --------------------------------------------------------

        lane_center_x = (left_lane[0] + right_lane[0]) // 2
        lane_center_y = height

        cv2.circle(
            frame,
            (lane_center_x, lane_center_y),
            8,
            (0, 255, 255),
            -1
        )

        cv2.putText(
            frame,
            "Lane Centre",
            (lane_center_x - 50, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

        # --------------------------------------------------------
        # Vehicle Centre
        # --------------------------------------------------------

        vehicle_center_x = width // 2
        vehicle_center_y = height

        cv2.circle(
            frame,
            (vehicle_center_x, vehicle_center_y),
            8,
            (255, 255, 0),
            -1
        )

        cv2.putText(
            frame,
            "Vehicle",
            (vehicle_center_x - 35, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            2
        )

        # Draw line between centres
        cv2.line(
            frame,
            (vehicle_center_x, vehicle_center_y),
            (lane_center_x, lane_center_y),
            (255, 255, 255),
            2
        )

        # --------------------------------------------------------
        # Offset
        # --------------------------------------------------------

        offset = calculate_offset(
            vehicle_center_x,
            lane_center_x
        )

        cv2.putText(
            frame,
            f"Offset : {offset} px",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # --------------------------------------------------------
        # Steering Direction
        # --------------------------------------------------------

        direction = steering_direction(offset)

        cv2.putText(
            frame,
            direction,
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # --------------------------------------------------------
    # FPS Counter
    # --------------------------------------------------------

    current_time = time.time()

    fps = 1.0 / max(current_time - previous_time, 1e-6)
    previous_time = current_time

    cv2.putText(
        frame,
        f"FPS : {fps:.2f}",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Save & Display
    # --------------------------------------------------------

    writer.write(frame)

    cv2.imshow("Lane Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped by user.")
        break