import cv2
from ultralytics import YOLO

# 1. Load the Model
model = YOLO('yolov8n.pt') 

# 2. Open the Video
cap = cv2.VideoCapture("traffic.mp4")

# 3. Define the Counting Line
# We will draw a line at this Y-coordinate (height)
LINE_POSITION = 320 
# This helps us ensure we only count a car once
counted_ids = set() 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for a cleaner view
    frame = cv2.resize(frame, (1020, 500))

    # 4. Run Tracking (persist=True is key for counting!)
    # This assigns a unique ID to every car
    results = model.track(frame, persist=True, stream=True)

    # 5. Draw the Counting Line (Green)
    cv2.line(frame, (0, LINE_POSITION), (1020, LINE_POSITION), (0, 255, 0), 2)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Get the ID of the object (if it has one)
            if box.id is None:
                continue
            id = int(box.id[0])

            # Get the coordinates of the box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Calculate the Center Point of the car
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Draw a small dot at the center of the car
            cv2.circle(frame, (cx, cy), 4, (255, 0, 255), -1)

            # 6. Check if the center point crosses the line
            # We check a small range (offset) around the line
            if (LINE_POSITION - 6) < cy < (LINE_POSITION + 6):
                if id not in counted_ids:
                    counted_ids.add(id)
                    # Change line color to Red briefly to show a count happened
                    cv2.line(frame, (0, LINE_POSITION), (1020, LINE_POSITION), (0, 0, 255), 2)

            # Draw a cleaner label (Class Name + ID)
            # This replaces the messy default labels
            # label = f"{model.names[int(box.cls[0])]} {id}"
            # cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # 7. Display the Total Count on screen
    cv2.putText(frame, f"Vehicle Count: {len(counted_ids)}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Traffic Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()