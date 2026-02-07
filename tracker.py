import math


class Tracker:
    """
    Simple centroid-based tracker
    Assigns a unique ID to each detected object
    """

    def __init__(self):
        self.center_points = {}   # Stores object ID and its center point
        self.id_count = 0         # Counter for new object IDs

    def update(self, objects_rect):
        """
        objects_rect: list of bounding boxes [x1, y1, x2, y2]
        Returns: list of bounding boxes with IDs
        """

        objects_bbs_ids = []

        # Loop through detected objects
        for rect in objects_rect:
            x1, y1, x2, y2 = rect

            # Calculate center point
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            same_object_detected = False

            # Compare with existing objects
            for obj_id, pt in self.center_points.items():
                dist = math.hypot(cx - pt[0], cy - pt[1])

                # If distance is small, consider same object
                if dist < 35:
                    self.center_points[obj_id] = (cx, cy)
                    objects_bbs_ids.append([x1, y1, x2, y2, obj_id])
                    same_object_detected = True
                    break

            # New object detected
            if not same_object_detected:
                self.center_points[self.id_count] = (cx, cy)
                objects_bbs_ids.append([x1, y1, x2, y2, self.id_count])
                self.id_count += 1

        # Keep only active objects
        new_center_points = {}
        for obj_bb_id in objects_bbs_ids:
            _, _, _, _, object_id = obj_bb_id
            new_center_points[object_id] = self.center_points[object_id]

        self.center_points = new_center_points.copy()
        return objects_bbs_ids
